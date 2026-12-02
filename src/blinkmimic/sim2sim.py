"""Native MuJoCo / ONNX player with minimal ONNX + JSON exports.

Minimal exports load repository models/references in memory. Legacy full bundles
remain supported. Reference wraps never reset controller or physics.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np


def rotation(quat):
    matrix = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(matrix, np.asarray(quat, dtype=np.float64))
    return matrix.reshape(3, 3)


class NativeSimulation:
    def __init__(self, config_path, motion_path=None, *, chair_height=None, chair_distance=None, chair_geometry=None, chair_thickness=None):
        import onnxruntime as ort

        path = Path(config_path).resolve()
        self.config = c = json.loads(path.read_text())
        if chair_geometry is not None:
            if chair_geometry not in ('seat', 'solid') or c['schema_version'] not in (3, 4, 5):
                raise ValueError('chair_geometry requires a source-based deployment and seat/solid mode')
            chairs = c['training_args'].get('chairs')
            if not chairs:
                raise ValueError('chair_geometry requires a saved chair configuration')
            for chair in chairs.values():
                chair['geometry'] = chair_geometry
                if chair_geometry == 'seat':
                    chair.pop('seat_thickness_min', None)
        if c["schema_version"] not in (1, 2, 3, 4, 5):
            raise ValueError("Unsupported deployment schema_version")
        self.external_goal = c["schema_version"] in (3, 4, 5)
        self.explicit_linkage = c["schema_version"] == 4
        if motion_path is not None and not self.external_goal:
            raise ValueError("Legacy exports embed the reference motion; re-export the checkpoint to select another motion")
        if c["schema_version"] in (2, 3, 4, 5):
            from blinkmimic.native_assets import load_assets
            self.model, self.reference = load_assets(path, c, motion_path)
        else:
            model_path = path.parent / c["model"]
            self.model = (mujoco.MjModel.from_binary_path(str(model_path)) if model_path.suffix == ".mjb"
                          else mujoco.MjModel.from_xml_path(str(model_path)))
            with np.load(path.parent / c["reference"], allow_pickle=False) as source:
                self.reference = {k: source[k] for k in source.files}
        m = self.model
        self.chair_height = None
        self.chair_distance = None
        self.chair_thickness = None
        if chair_distance is not None:
            if not math.isfinite(chair_distance) or chair_distance <= 0:
                raise ValueError('chair distance must be finite and positive')
            if 'chair_pose' not in self.reference:
                raise ValueError('--chair_distance requires a reference scene with a chair')
        if chair_height is not None and "chair_pose" not in self.reference:
            raise ValueError("--chair_height requires a reference scene with a chair")
        if chair_thickness is not None and 'chair_pose' not in self.reference:
            raise ValueError('--chair_thickness requires a reference scene with a chair')
        if "chair_pose" in self.reference:
            half_thickness = float(m.geom("chair/seat_collision").size[2])
            pose = np.asarray(self.reference["chair_pose"], dtype=np.float64).copy()
            height = float(pose[2] + half_thickness) if chair_height is None else float(chair_height)
            solid = self.reference.get('chair_solid', False)
            if not math.isfinite(height) or height <= 0:
                raise ValueError('chair height must be finite and positive')
            if chair_thickness is None:
                if not solid and height <= 2 * half_thickness:
                    raise ValueError('chair height must be greater than the seat thickness')
                thickness = height if solid else 2 * half_thickness
            else:
                thickness = float(chair_thickness)
                if not math.isfinite(thickness) or not 0 < thickness <= height:
                    raise ValueError('chair thickness must be finite, positive and no greater than chair height')
            from .chairs import set_native_chair_size
            size = m.geom('chair/seat_collision').size.copy()
            size[2] = thickness / 2
            set_native_chair_size(m, size)
            pose[2] = height - thickness / 2
            # Overrides stay in memory and survive manual resets.
            self.reference['chair_pose'] = pose
            self.chair_height = height
            self.chair_thickness = thickness
        self.data = mujoco.MjData(m)
        self.dt = float(c["control_dt"])
        self.decimation = int(c["decimation"])
        if (self.decimation < 1 or not math.isclose(m.opt.timestep, c["physics_dt"])
                or not math.isclose(self.dt, self.decimation * m.opt.timestep)):
            raise ValueError("Model timestep, physics_dt and control_dt / decimation disagree")
        self.joint_ids = np.array([m.joint(n).id for n in c["model_joint_names"]])
        self.qadr = m.jnt_qposadr[self.joint_ids]
        self.vadr = m.jnt_dofadr[self.joint_ids]
        self.actuator_ids = np.array([m.actuator(n).id for n in c["actuator_names"]])
        self.motor_pd = None
        if c['schema_version'] == 5:
            from .f1_motor_pd.playback import NativeMotorPD
            self.motor_pd = NativeMotorPD(m, self.actuator_ids)
        driven_ids = ([m.joint(n).id for n in c['motor_joint_names']]
                      if self.motor_pd is not None else self.joint_ids)
        for aid, jid in zip(self.actuator_ids, driven_ids, strict=True):
            if m.actuator_trnid[aid, 0] != jid:
                raise ValueError("Actuator-to-joint order does not match the policy")
        root = m.joint(c["root_joint"]).id
        if m.jnt_type[root] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("The root joint must be free")
        self.root_qadr, self.root_vadr = int(m.jnt_qposadr[root]), int(m.jnt_dofadr[root])
        self.root_body_id = m.body(c["root_body"]).id
        self.default_q = np.asarray(c["default_joint_pos"], dtype=np.float32)
        self.alpha = np.asarray(c["action_scale"], dtype=np.float32)
        self.J = len(self.joint_ids)
        self.H = int(c["observation_history"])
        self.O = int(c["observation_dim"])
        if (self.O != 3 * self.J + 12 or self.H < 1
                or self.default_q.shape != (self.J,) or self.alpha.shape != (self.J,)):
            raise ValueError("Invalid observation or joint dimensions in deploy.json")
        self.T = len(self.reference["q"]) if self.external_goal else int(c["num_frames"])
        for key, width in (("root_p", 3), ("root_quat", 4), ("root_v", 3),
                           ("root_w", 3), ("q", self.J), ("qd", self.J)):
            value = self.reference[key]
            if self.T < 2 or value.shape != (self.T, width) or not np.isfinite(value).all():
                raise ValueError(f"Invalid reference array: {key}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path.parent / c["policy"]), sess_options=opts,
                                           providers=["CPUExecutionProvider"])
        inputs = {x.name: x.shape for x in self.session.get_inputs()}
        expected_inputs = {"obs_history": [1, self.H, self.O]}
        if self.external_goal:
            expected_inputs["goal"] = [1, c["goal_dim"]]
            if (self.reference["goal"].shape != (self.T, c["goal_dim"])
                    or not np.isfinite(self.reference["goal"]).all()):
                raise ValueError("Invalid reference goal dimensions/values")
        else:
            expected_inputs["time_step"] = [1, 1]
        if inputs != expected_inputs:
            raise ValueError(f"ONNX input layout disagrees with deploy.json: {inputs}")
        self.step_count = 0
        self.reference_step = 0
        self.manual_resets = 0
        self.previous_action = np.zeros(self.J, np.float32)
        self.history = None
        self.controller = None
        self.max_abs_torque = 0.0
        if self.explicit_linkage:
            import torch
            from blinkmimic.f1_linkage.controller import LinkageController
            actuation = c["actuation"]
            if (not math.isclose(actuation["physics_dt"], c["physics_dt"])
                    or not math.isclose(actuation["control_dt"], self.dt)):
                raise ValueError("Actuation snapshot timestep differs from the deployment configuration")
            self.controller = LinkageController(actuation, 1, "cpu", dtype=torch.float32)
        self._initialize_reference_state()
        if chair_distance is not None:
            from .chair_distance import place_native_chair
            self.reference['chair_pose'] = place_native_chair(
                m, self.data.qpos, self.reference['chair_pose'], chair_distance,
                self.data.qpos[self.root_qadr:self.root_qadr + 2])
            self.chair_distance = float(chair_distance)
            self._initialize_reference_state()
        self.min_root_height = float(self.data.qpos[self.root_qadr + 2])
        self.max_abs_action = 0.0

    def _initialize_reference_state(self):
        """Restore a consistent physical state and controller state at reference frame 0."""
        m = self.model
        mujoco.mj_resetData(m, self.data)
        self.reference_step = 0
        self.previous_action.fill(0.)
        self.history = None
        ref = self.reference
        if "chair_pose" in ref:
            mid = m.body("chair/seat").mocapid[0]
            self.data.mocap_pos[mid] = ref["chair_pose"][:3]
            self.data.mocap_quat[mid] = ref["chair_pose"][3:]
        qa, va = self.root_qadr, self.root_vadr
        self.data.qpos[qa:qa + 3] = ref["root_p"][0]
        self.data.qpos[qa + 3:qa + 7] = ref["root_quat"][0]
        q = ref["q"][0].copy()
        limited = m.jnt_limited[self.joint_ids].astype(bool)
        q[limited] = np.clip(q[limited], m.jnt_range[self.joint_ids[limited], 0],
                            m.jnt_range[self.joint_ids[limited], 1])
        qd = ref["qd"][0].copy()
        if self.controller is not None:
            import torch
            q, qd = self.controller.reset(torch.as_tensor(q[None], dtype=torch.float32),
                                          torch.as_tensor(qd[None], dtype=torch.float32))
            q, qd = q[0].numpy(), qd[0].numpy()
        if self.motor_pd is not None:
            q, qd = self.motor_pd.reset(self.data, q, qd)
        self.data.qpos[self.qadr] = q
        self.data.qvel[va:va + 3] = ref["root_v"][0]
        self.data.qvel[va + 3:va + 6] = rotation(ref["root_quat"][0]).T @ ref["root_w"][0]
        self.data.qvel[self.vadr] = qd
        if self.motor_pd is None:
            self.data.ctrl[self.actuator_ids] = 0. if self.controller is not None else q
        mujoco.mj_forward(m, self.data)
        self._expected_sim_time = float(self.data.time)

    def reset(self):
        """Explicit manual reset. Reference wraparound never calls this method."""
        self._initialize_reference_state()
        self.manual_resets += 1
        print("Manual reset: restored reference frame 0, physics state and controller history.", flush=True)

    @property
    def frame(self):
        return self.reference_step % self.T

    @property
    def cycles(self):
        return self.reference_step // self.T

    def observe(self):
        qa, va = self.root_qadr, self.root_vadr
        R = rotation(self.data.qpos[qa + 3:qa + 7])
        ref_R = rotation(self.reference["root_quat"][self.frame])
        # Free-joint angular qvel is already in the root frame (linear qvel is world).
        return np.concatenate((self.data.qpos[self.qadr] - self.default_q,
            self.data.qvel[self.vadr], self.data.qvel[va + 3:va + 6], -R[2],
            self.previous_action, (R.T @ ref_R)[:, :2].reshape(6))).astype(np.float32)

    def _joint_feedback(self):
        import torch
        return (torch.as_tensor(self.data.qpos[self.qadr][None], dtype=torch.float32),
                torch.as_tensor(self.data.qvel[self.vadr][None], dtype=torch.float32))

    def _check_linkage_fault(self):
        if bool(self.controller.fault.any()):
            self.data.ctrl[self.actuator_ids] = 0.
            raise RuntimeError("Linkage controller feedback fault: unsafe/singular transmission; "
                               "torques cleared, manually reset before continuing")

    def step(self):
        # The passive viewer's Backspace/UI Reset clears mjData only, placing the
        # free root at qpos0 (z=0 for G1). Recover before any policy/physics update
        # can act on that deeply penetrating pose or stale observation history.
        if self.data.time < self._expected_sim_time - 1e-8:
            self.reset()
        obs = self.observe()
        if self.history is None:
            self.history = np.repeat(obs[None, None], self.H, axis=1)
        else:
            self.history[:, :-1] = self.history[:, 1:].copy()
            self.history[0, -1] = obs
        feeds = {"obs_history": self.history}
        if self.external_goal:
            feeds["goal"] = self.reference["goal"][self.frame:self.frame + 1]
        else:
            # Bounded input avoids float32 integer precision loss in long-running controllers.
            feeds["time_step"] = np.array([[self.frame]], dtype=np.float32)
        action = self.session.run(["actions"], feeds)[0].reshape(-1)
        if action.shape != (self.J,) or not np.isfinite(action).all():
            if self.controller is not None:
                self.data.ctrl[self.actuator_ids] = 0.
                self.controller.check_feedback(*self._joint_feedback())
                self._check_linkage_fault()
            if self.motor_pd is not None:
                self.motor_pd.commands += 1
                self.motor_pd.faults += 1
            raise RuntimeError("The ONNX policy produced an invalid action")
        target = self.default_q + self.alpha * action
        if self.config['robot'] in ('f1_forward_nominal', 'f1_forward_rand', 'f1_forward_rand_linkage', 'f1_nosit_rand_linkage'):
            target = np.clip(target, self.model.jnt_range[self.joint_ids,0], self.model.jnt_range[self.joint_ids,1])
        if self.motor_pd is not None:
            self.motor_pd.command(self.data, target)
        elif self.controller is None:
            self.data.ctrl[self.actuator_ids] = target
        else:
            import torch
            target = torch.as_tensor(target[None], dtype=torch.float32)
        before = self.data.time
        for _ in range(self.decimation):
            if self.controller is not None:
                q, qd = self._joint_feedback()
                torque = self.controller.compute(target, q, qd)
                self._check_linkage_fault()
                if not bool(torque.isfinite().all()):
                    self.data.ctrl[self.actuator_ids] = 0.
                    raise RuntimeError("Linkage controller produced invalid torque; torques cleared")
                self.data.ctrl[self.actuator_ids] = torque[0].numpy()
                self.max_abs_torque = max(self.max_abs_torque, float(torque.abs().max()))
            mujoco.mj_step(self.model, self.data)
            if self.motor_pd is not None:
                self.max_abs_torque = max(self.max_abs_torque, float(np.abs(self.data.actuator_force[self.actuator_ids]).max()))
        if self.controller is not None:
            self.controller.check_feedback(*self._joint_feedback())
            self._check_linkage_fault()
        if (not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                or not math.isclose(self.data.time - before, self.dt, abs_tol=1e-8)):
            if self.controller is not None:
                self.data.ctrl[self.actuator_ids] = 0.
            raise RuntimeError("MuJoCo numerical divergence or internal reset detected")
        self.previous_action[:] = action
        self.step_count += 1
        self.reference_step += 1
        self._expected_sim_time = float(self.data.time)
        self.min_root_height = min(self.min_root_height, float(self.data.qpos[self.root_qadr + 2]))
        self.max_abs_action = max(self.max_abs_action, float(np.abs(action).max()))

    def summary(self):
        result = {"steps": self.step_count, "cycles": self.cycles, "reference_frame": self.frame,
                "sim_time": float(self.data.time), "policy_updates": self.step_count,
                "reference_steps": self.reference_step, "manual_resets": self.manual_resets,
                "min_root_height": self.min_root_height, "max_abs_action": self.max_abs_action,
                "state_finite": bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())}
        if self.controller is not None:
            result["max_abs_torque"] = self.max_abs_torque
            result["actuation_fault"] = bool(self.controller.fault.any())
            result["actuation_diagnostics"] = {k: float(v) for k, v in self.controller.metrics().items()}
        if self.motor_pd is not None:
            result['motor_projection_rate'] = self.motor_pd.projections / max(1, self.motor_pd.commands)
            result['motor_command_faults'] = self.motor_pd.faults
            result['max_abs_torque'] = self.max_abs_torque
        if self.chair_height is not None:
            result["chair_height"] = self.chair_height
            result["chair_thickness"] = self.chair_thickness
        if self.chair_distance is not None:
            result['chair_distance'] = self.chair_distance
        return result

    def draw_reference(self, scene, offset=None):
        """Blue reference skeleton, anchored to the robot's current xy for visibility."""
        scene.ngeom = 0
        if "body_p" not in self.reference:
            return
        p = self.reference["body_p"][self.frame].copy()
        p[:, :2] += self.data.qpos[self.root_qadr:self.root_qadr + 2] - self.reference["root_p"][self.frame, :2]
        if offset is not None:
            p += offset
        for child, parent in enumerate(self.config.get("reference_parents", [])):
            if parent < 0 or scene.ngeom >= scene.maxgeom:
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                               np.zeros(3), np.eye(3).ravel(), np.array([.15, .5, 1., .5]))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .018, p[parent], p[child])
            scene.ngeom += 1


def play(config_path, *, headless=False, steps=0, cycles=0, speed=1., show_reference=True, motion_path=None,
         chair_height=None, chair_distance=None, chair_geometry=None, chair_thickness=None,
         grid=(1, 1), spacing=2., grid_mesh="original"):
    sim = NativeSimulation(config_path, motion_path=motion_path, chair_height=chair_height,
                           chair_distance=chair_distance, chair_geometry=chair_geometry, chair_thickness=chair_thickness)
    limit = min(x for x in (steps, cycles * sim.T) if x > 0) if steps or cycles else None
    print(f"Native MuJoCo / ONNX: {sim.T} frames, {sim.T * sim.dt:.2f}s per loop; "
          f"control {1 / sim.dt:g}Hz, physics {1 / sim.model.opt.timestep:g}Hz", flush=True)
    if sim.chair_height is not None:
        print(f"Chair seat-top height: {sim.chair_height:.4f} m (fixed during playback and resets)", flush=True)
    if sim.chair_thickness is not None:
        print(f"Chair thickness: {sim.chair_thickness:.4f} m", flush=True)
    if sim.chair_distance is not None:
        print(f"Chair standing nearest-leg surface gap: {sim.chair_distance:.4f} m "
              '(chair fixed during playback and resets)', flush=True)
    print("Reference loops preserve robot state, observation history and previous actions.", flush=True)

    def tick():
        previous_cycle = sim.cycles
        sim.step()
        if sim.cycles > previous_cycle:
            print(f"reference loop {sim.cycles} completed | policy step {sim.step_count} | "
                  f"sim time {sim.data.time:.2f}s | root height {sim.data.qpos[sim.root_qadr + 2]:.3f}m", flush=True)

    try:
        if headless:
            while limit is None or sim.step_count < limit:
                tick()
        else:
            import mujoco.viewer

            display = None
            original = None
            if tuple(grid) != (1, 1):
                from .playback_grid import OriginalMeshGrid, PlaybackGrid
                if grid_mesh == "original":
                    original = OriginalMeshGrid(sim.model, grid, spacing)
                    # Scale camera clipping and fog to the formation, not a single robot.
                    sim.model.stat.extent = max(sim.model.stat.extent, (max(grid)-1) * spacing)
                else:
                    display = PlaybackGrid(sim.model, grid, spacing)
                    display.update(sim.data)
                print(f"Synchronized display: {grid[0]} x {grid[1]}, spacing {spacing:g} m, "
                      f"{grid_mesh} meshes", flush=True)
            target = display or sim
            with mujoco.viewer.launch_passive(target.model, target.data) as viewer:
                layout = original or display
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = (
                    (layout.distance, 90, -37) if layout else (3.5, 135, -15))
                deadline = time.perf_counter()
                while viewer.is_running() and (limit is None or sim.step_count < limit):
                    tick()
                    with viewer.lock():
                        viewer.cam.lookat[:] = sim.data.qpos[sim.root_qadr:sim.root_qadr + 3]
                        if display:
                            display.update(sim.data)
                        viewer.user_scn.ngeom = 0
                        if show_reference:
                            sim.draw_reference(viewer.user_scn, display.reference_offset if display else None)
                        if original:
                            viewer.cam.lookat[:] += original.camera_offset
                            mujoco.mj_kinematics(sim.model, sim.data)
                            original.append_copies(sim.data, viewer.opt, viewer.user_scn)
                    viewer.sync()
                    deadline += sim.dt / speed
                    delay = deadline - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        deadline = time.perf_counter()
    except KeyboardInterrupt:
        print("Stopped by user.", flush=True)
    result = sim.summary()
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ckpt", type=Path, help=".pt checkpoint: export a bundle, then play it")
    source.add_argument("--bundle", type=Path, help="exported directory or deploy.json; skip ONNX export")
    parser.add_argument("--motion", help="reference CSV/NPZ path or clip name (NPZ requires a compatible robot loader)")
    parser.add_argument("--chair_height", type=float, default=None, metavar="METERS",
                        help="playback-only seat-top height override; default: saved nominal height")
    parser.add_argument('--chair_distance', type=float, default=None, metavar='METERS',
                        help='playback-only nearest-leg surface gap at standing frame 0; default: saved nominal XY')
    parser.add_argument('--chair_geometry', choices=('seat', 'solid'), default=None,
                        help='playback-only geometry override; default: saved training geometry')
    parser.add_argument('--chair_thickness', type=float, default=None, metavar='METERS',
                        help='playback-only full chair thickness; 0.02 for a 2 cm seat, default: saved nominal geometry')
    parser.add_argument("--robot", help="robot task (default: checkpoint args.robot, or g1 without a checkpoint)")
    parser.add_argument("--list_motions", action="store_true")
    parser.add_argument("--export_only", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, default=0, help="stop after N policy updates; 0: unlimited")
    parser.add_argument("--cycles", type=int, default=0, help="stop after N reference loops; 0: unlimited")
    parser.add_argument("--speed", type=float, default=1., help="viewer playback speed")
    parser.add_argument("--grid", type=int, nargs=2, default=(1, 1), metavar=("ROWS", "COLS"),
                        help="display synchronized visual copies in one window; default: one robot")
    parser.add_argument("--grid_mesh", choices=("original", "simple"), default="original",
                        help="grid appearance: original robot meshes (default) or simplified silhouettes")
    parser.add_argument("--spacing", type=float, default=2., metavar="METERS",
                        help="center-to-center grid spacing on both axes (default: 2)")
    parser.add_argument("--no_reference", action="store_true", help="hide the blue reference skeleton")
    parser.add_argument("--summary", type=Path, help="write playback statistics as JSON")
    args = parser.parse_args()
    if min(args.grid) < 1 or not math.isfinite(args.spacing) or args.spacing <= 0:
        parser.error("--grid dimensions and --spacing must be positive and spacing finite")
    if tuple(args.grid) != (1, 1) and (args.headless or args.export_only):
        parser.error("--grid requires viewer playback")
    if args.chair_geometry is not None and args.export_only:
        parser.error('--chair_geometry applies to playback; omit --export_only')
    if args.chair_thickness is not None:
        if not math.isfinite(args.chair_thickness) or args.chair_thickness <= 0:
            parser.error('--chair_thickness must be finite and positive')
        if args.export_only:
            parser.error('--chair_thickness applies to playback; omit --export_only')
    if args.list_motions:
        from blinkmimic.robot import get_robot
        robot_name = args.robot
        if robot_name is None and args.ckpt:
            import torch
            robot_name = torch.load(args.ckpt, map_location="cpu", weights_only=False)["args"].get("robot")
        robot = get_robot(robot_name or "g1")
        patterns = (robot.motion_glob,) if isinstance(robot.motion_glob, str) else robot.motion_glob
        paths = sorted({p for pattern in patterns for p in Path(robot.motion_dir).glob(pattern)})
        print("\n".join(p.stem for p in paths))
        return
    if args.steps < 0 or args.cycles < 0 or not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--steps/--cycles must be nonnegative; --speed must be finite and positive")
    if args.chair_height is not None:
        if not math.isfinite(args.chair_height) or args.chair_height <= 0:
            parser.error("--chair_height must be finite and positive")
        if args.export_only:
            parser.error("--chair_height applies to playback; omit --export_only")
    if args.chair_distance is not None:
        if not math.isfinite(args.chair_distance) or args.chair_distance <= 0:
            parser.error('--chair_distance must be finite and positive')
        if args.export_only:
            parser.error('--chair_distance applies to playback; omit --export_only')
    if args.headless and not args.export_only and not (args.steps or args.cycles):
        parser.error("--headless requires --steps or --cycles")
    if args.ckpt:
        if not args.motion:
            parser.error("--ckpt requires --motion (reference path or clip name)")
        from blinkmimic.export_onnx import export_bundle
        config = export_bundle(args.ckpt, args.motion, args.robot)
    else:
        config = args.bundle or Path(__file__).with_name("deploy.json")
        if config.is_dir():
            config = config / "deploy.json"
        if not config.is_file():
            parser.error("Provide --ckpt and --motion, or --bundle pointing to an exported bundle")
    if args.export_only:
        print(f"Export ready: {config}")
        return
    result = play(config, headless=args.headless, steps=args.steps, cycles=args.cycles,
                  speed=args.speed, show_reference=not args.no_reference,
                  motion_path=args.motion if not args.ckpt else None, chair_height=args.chair_height,
                  chair_distance=args.chair_distance, chair_geometry=args.chair_geometry, chair_thickness=args.chair_thickness,
                  grid=args.grid, spacing=args.spacing, grid_mesh=args.grid_mesh)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
