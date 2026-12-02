"""Export a policy checkpoint to ONNX with one reference motion baked in (BeyondMimic-style deployment layout).

The motion goes through the training preprocessing (resampled to 50 Hz, finite-difference velocities,
goal features of the next K frames), so any motion file (*.csv) the robot's loader reads can be baked in.

Inputs:  obs_history (1, H, O)  raw observations, oldest first, layout of blinkmimic.mdp.MDP.obs:
                                q - q0, qd, root angular velocity (root frame), projected gravity,
                                previous action, reference-relative root orientation (6D)
         time_step   (1, 1)     reference frame at 50 Hz from the start of the motion (float)
Outputs: actions (1, J)         joint targets are q0 + action_scale * actions
         joint_pos, joint_vel (1, J), body_pos_w, body_quat_w (wxyz), body_lin_vel_w, body_ang_vel_w
                                (1, B, .): the reference at time_step (tracked bodies, body 0 = root)
         next_anchor_quat_w (1, 4)  root orientation at time_step + 1: the reference the next
                                observation's relative orientation is taken against
PD gains, default pose, action scale and the observation layout are in the ONNX metadata.

Usage: python tools/export_onnx.py --robot g1 --ckpt logs/<run>/ckpt_003500.pt \
           --motion data/lafan1_g1/dance1_subject2.csv --out logs/<run>/dance1_subject2.onnx
"""

import argparse
import os
import re

import onnx
import torch
from torch import nn

import blinkmimic.networks as networks
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import obs_dim
from blinkmimic.motion import CONTROL_DT, MotionLib
from blinkmimic.networks import Policy, check_pruned, policy_kwargs
from blinkmimic.robot import RobotSpec
from blinkmimic.rotations import mat_to_quat

OUTPUTS = ["actions", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w", "next_anchor_quat_w"]


class PolicyWithMotion(nn.Module):
    def __init__(self, pi: Policy, motion: MotionLib, K: int, loop: bool = False):
        super().__init__()
        self.pi = pi
        f = torch.arange(motion.num_frames)
        self.register_buffer("goal", motion.goal(f, K))
        self.register_buffer("q", motion.q)
        self.register_buffer("qd", motion.qd)
        self.register_buffer("body_p", motion.body_p)
        self.register_buffer("body_quat", mat_to_quat(motion.body_R))
        self.register_buffer("body_v", motion.body_v)
        self.register_buffer("body_w", motion.body_w)
        self.last = motion.num_frames - 1
        self.loop = loop

    def forward(self, obs_history: torch.Tensor, time_step: torch.Tensor):
        f = time_step.round().long().reshape(-1)
        f = f.remainder(self.last + 1) if self.loop else f.clamp(0, self.last)
        f1 = (f + 1).remainder(self.last + 1) if self.loop else (f + 1).clamp(max=self.last)
        a = self.pi(obs_history, self.goal[f])
        return a, self.q[f], self.qd[f], self.body_p[f], self.body_quat[f], self.body_v[f], self.body_w[f], self.body_quat[f1, 0]


def pd_gains(robot: RobotSpec, actuation=None) -> tuple[list[float], list[float]]:
    explicit = actuation if actuation is not None else getattr(robot, "actuation", None)
    if explicit is not None:
        from blinkmimic.native_assets import actuation_values
        return list(actuation_values(explicit, "kp")), list(actuation_values(explicit, "kd"))
    acts = robot.robot_cfg().articulation.actuators
    kp, kd = [], []
    for n in robot.joint_names:
        act = next(a for a in acts if any(re.fullmatch(p, n) for p in a.target_names_expr))
        kp.append(act.stiffness), kd.append(act.damping)
    return kp, kd


def export_policy(ckpt, motion_path, out, robot_name=None, loop=False, *, embed_motion=True):
    """Export the deployed (EMA, when trained) policy and validate fp32 ONNX inference."""
    dev = "cpu"
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    robot_name = robot_name or ck["args"].get("robot", "g1")
    if ck["args"].get("robot", robot_name) != robot_name:
        raise ValueError("Checkpoint robot does not match --robot")
    from blinkmimic.chairs import chair_table
    from blinkmimic.native_assets import checkpoint_robot
    robot, actuation = checkpoint_robot(robot_name, ck["args"])
    check_pruned(ck["args"], nets_only=True, what=str(ckpt))
    K, Hh = ck["args"]["goal_frames"], ck["args"]["hist"]
    motion = MotionLib([str(motion_path)], Kinematics(robot, dev), dev, robot.load_motion)
    if robot.chairs is not None:
        chair_table(robot.chairs, motion.names, "cpu")
    networks.AMP_DTYPE = None  # fp32 graph (training ran the MLPs under bf16 autocast)
    widths = lambda key: tuple(int(x) for x in ck["args"].get(key, "2048,1024,512,256").split(","))  # noqa: E731
    pi = Policy(obs_dim(robot.num_joints), motion.goal_dim(K), robot.num_joints, hist=Hh, enc_hidden=widths("enc_hidden"),
                dec_hidden=widths("dec_hidden"), **policy_kwargs(ck["args"], robot))  # fmt: skip
    pi.load_state_dict(ck["pi"])
    model = (PolicyWithMotion(pi, motion, K, loop=loop) if embed_motion else pi).eval()

    obs = torch.zeros(1, Hh, obs_dim(robot.num_joints))
    reference_input = torch.zeros(1, 1) if embed_motion else motion.goal(torch.tensor([0]), K)
    reference_name = "time_step" if embed_motion else "goal"
    torch.onnx.export(model, (obs, reference_input), str(out), input_names=["obs_history", reference_name],
                      output_names=OUTPUTS if embed_motion else ["actions"],
                      opset_version=18, dynamo=False)  # fmt: skip

    kp, kd = pd_gains(robot, actuation)
    fmt = lambda xs: ",".join(f"{float(x):.6g}" for x in xs)  # noqa: E731
    meta = {
        "run_path": os.path.abspath(ckpt), "robot": robot.name,
        "joint_names": ",".join(robot.joint_names),
        "joint_stiffness": fmt(kp),
        "joint_damping": fmt(kd),
        "default_joint_pos": fmt(robot.default_joint_pos_list()),
        "action_scale": fmt(robot.action_scale_list()),
        "command_names": "motion",
        "observation_names": "joint_pos,joint_vel,base_ang_vel,projected_gravity,actions,motion_anchor_ori_b",
        "observation_history": str(Hh),
        "goal_frames": str(K),
        "control_dt": str(CONTROL_DT),
        "anchor_body_name": robot.tracked_bodies[0],
        "body_names": ",".join(robot.tracked_bodies),
        "goal_boundary": "clamp future goal frames at clip end, as in training",
        "reference_mode": "embedded" if embed_motion else "external_goal",
    }
    if robot.chairs is not None:
        import json
        meta["chairs"] = json.dumps(robot.chairs, sort_keys=True)
    if embed_motion:
        meta.update(motion=os.path.splitext(os.path.basename(motion_path))[0],
                    motion_num_frames=str(motion.num_frames),
                    anchor_quat_w_init=fmt(model.body_quat[0, 0]), reference_loop=str(loop).lower())
    else:
        meta["goal_dim"] = str(motion.goal_dim(K))
    if actuation is not None:
        import json
        meta["actuation"] = json.dumps(actuation, sort_keys=True)
        if actuation['type'] == 'implicit_motor_pd':
            meta['motor_joint_names'] = ','.join(actuation['motor_names25'])
            meta['motor_stiffness'] = meta.pop('joint_stiffness')
            meta['motor_damping'] = meta.pop('joint_damping')
    m = onnx.load(out)
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v)
    onnx.checker.check_model(m)
    onnx.save(m, out)
    print(f"wrote {out}: it {ck['iteration']}, reference mode {meta['reference_mode']}, "
          f"obs_history (1, {Hh}, {obs.shape[-1]})")

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed: skipped the ONNX vs torch check")
        return ck, robot, motion, None
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(out), sess_options=options, providers=["CPUExecutionProvider"])
    err = 0.0
    rng = torch.Generator().manual_seed(0)
    frames = torch.randint(0, motion.num_frames, (60,), generator=rng).tolist()
    frames += [0, motion.num_frames - 1, motion.num_frames, 2 * motion.num_frames + 1]
    with torch.no_grad():
        for f in frames:
            o = pi.obs_norm.mean + pi.obs_norm.std() * torch.randn(1, Hh, obs.shape[-1], generator=rng)
            reference_input = (torch.tensor([[float(f)]]) if embed_motion
                               else motion.goal(torch.tensor([f % motion.num_frames]), K))
            ref = model(o, reference_input)
            if not embed_motion:
                ref = (ref,)
            outputs = sess.run(None, {"obs_history": o.numpy(), reference_name: reference_input.numpy()})
            err = max(err, max((torch.from_numpy(x) - r).abs().max().item() for x, r in zip(outputs, ref)))
            for x, r in zip(outputs, ref):
                torch.testing.assert_close(torch.from_numpy(x), r, rtol=2e-4, atol=2e-4)
    print(f"ONNX vs torch (fp32), 64 frames including loop boundaries: max abs diff {err:.2e}")
    return ck, robot, motion, err


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robot", help="robot task (default: checkpoint args.robot, or g1 for legacy checkpoints)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--loop", action="store_true", help="wrap reference frames; preserve training goal preprocessing")
    a = ap.parse_args()
    export_policy(a.ckpt, a.motion, a.out, a.robot, loop=a.loop)


def export_bundle(ckpt_path, motion_path, robot_name=None):
    """Save exactly policy.onnx and deploy.json (including all training arguments)."""
    import hashlib
    import json
    import tempfile
    from dataclasses import asdict
    from importlib.metadata import version
    from pathlib import Path

    import mujoco
    import numpy as np
    import onnxruntime  # fail before starting export if the optional dependency is missing
    from blinkmimic.env import DECIMATION, PHYSICS_DT, make_sim
    from blinkmimic.native_assets import (actuation_values, build_model, configure_explicit_actuators,
                                         checkpoint_robot, resolve_motion, source_info)

    ckpt = Path(ckpt_path).expanduser().resolve(strict=True)
    args = torch.load(ckpt, map_location="cpu", weights_only=False)["args"]
    robot_name = robot_name or args.get("robot", "g1")
    if args.get("robot", robot_name) != robot_name:
        raise ValueError("Checkpoint robot does not match --robot")
    robot, actuation = checkpoint_robot(robot_name, args)
    motion_file = resolve_motion(motion_path, robot, args.get("motion_dir"))
    # Explicit linkage delay is training-only; native playback constructs the
    # same controller with randomize_delay=False (zero nominal delay).
    if robot.sensing.stateful or (robot.has_action_delay and actuation is None and robot.command_delay is None):
        raise ValueError("Native sim2sim currently supports stateless sensing and undelayed actuators")
    target = ckpt.parent / "exported" / ckpt.stem
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting {ckpt.name} + {motion_file.name} -> {target}", flush=True)

    with tempfile.TemporaryDirectory(prefix=f".{ckpt.stem}-", dir=target.parent) as work:
        stage = Path(work) / "bundle"
        stage.mkdir()
        checkpoint, robot, motion, error = export_policy(ckpt, motion_file, stage / "policy.onnx", robot_name,
                                                       embed_motion=False)
        # Compile in memory for exact actuator settings; never copy meshes/models.
        model = build_model(robot)
        physics = make_sim(robot).mujoco
        names = [f"robot/{n}" for n in robot.joint_names]
        joint_ids = np.array([model.joint(n).id for n in names])
        motor_pd = actuation is not None and actuation['type'] == 'implicit_motor_pd'
        actuator_names = names
        if motor_pd:
            from .f1_motor_pd.mechanics import DRIVE_NAMES
            from .native_assets import position_actuator_mapping
            drive_names = ['robot/' + n for n in DRIVE_NAMES]
            actuator_ids = position_actuator_mapping(model, drive_names)
            actuator_names = [model.actuator(int(i)).name for i in actuator_ids]
        else:
            actuator_ids = np.array([model.actuator(n).id for n in names])
        if actuation is not None and not motor_pd:
            configure_explicit_actuators(model, actuator_ids, joint_ids, actuation)
            mujoco.mj_setConst(model, mujoco.MjData(model))
        vadr = model.jnt_dofadr[joint_ids]
        root_ids = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(root_ids) != 1:
            raise ValueError("Expected one floating base in the exported model")
        tracked_ids = [model.body(f"robot/{n}").id for n in robot.tracked_bodies]
        parents = []
        for bid in tracked_ids:
            parent = int(model.body_parentid[bid])
            while parent and parent not in tracked_ids:
                parent = int(model.body_parentid[parent])
            parents.append(tracked_ids.index(parent) if parent in tracked_ids else -1)
        J = robot.num_joints
        blocks = [("joint_pos_minus_default", J), ("joint_vel", J), ("root_ang_vel_body", 3),
                  ("projected_gravity", 3), ("previous_raw_action", J), ("reference_relative_orientation_6d", 6)]
        offset, layout = 0, []
        for name, size in blocks:
            layout.append({"name": name, "slice": [offset, offset + size]})
            offset += size
        cfg = {
            "schema_version": 5 if motor_pd else 4 if actuation is not None else 3, "robot": robot.name,
            "checkpoint": {"name": ckpt.name, "iteration": checkpoint["iteration"],
                           "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()},
            "policy": "policy.onnx", "training_args": checkpoint["args"],
            "model_source": source_info(robot.mjcf_path, target),
            "motion_source": source_info(motion_file, target),
            "motion_name": motion_file.stem, "num_frames": motion.num_frames,
            "reference_mode": "external_goal", "goal_frames": checkpoint["args"]["goal_frames"],
            "goal_dim": motion.goal_dim(checkpoint["args"]["goal_frames"]),
            "goal_layout": {"per_future_frame": ["delta_root_pos_yaw[3]", "root_orientation_yaw_6d[6]",
                                                  "root_linear_velocity_body[3]", "root_angular_velocity_body[3]",
                                                  f"joint_pos[{J}]", f"joint_vel_times_0.1[{J}]"],
                            "frame_offsets": "1..goal_frames, clamp to last frame",
                            "origin": "current reference root position and yaw"},
            "joint_names": list(robot.joint_names), "model_joint_names": names, "actuator_names": actuator_names,
            **({"motor_joint_names": drive_names} if motor_pd else {}),
            "root_joint": model.joint(int(root_ids[0])).name, "root_body": f"robot/{robot.tracked_bodies[0]}",
            "tracked_body_names": list(robot.tracked_bodies), "reference_parents": parents,
            "default_joint_pos": robot.default_joint_pos_list(), "action_scale": robot.action_scale_list(),
            "joint_stiffness": (list(actuation_values(actuation, "kp")) if actuation is not None
                                else model.actuator_gainprm[actuator_ids, 0].tolist()),
            "joint_damping": (list(actuation_values(actuation, "kd")) if actuation is not None
                              else (-model.actuator_biasprm[actuator_ids, 2]).tolist()),
            "torque_limits": model.actuator_forcerange[actuator_ids].tolist(),
            "torque_limited": model.actuator_forcelimited[actuator_ids].astype(bool).tolist(),
            "target_position_limits": model.actuator_ctrlrange[actuator_ids].tolist(),
            "target_position_limited": model.actuator_ctrllimited[actuator_ids].astype(bool).tolist(),
            "joint_position_limits": model.jnt_range[joint_ids].tolist(),
            "joint_position_limited": model.jnt_limited[joint_ids].astype(bool).tolist(),
            "armature": model.dof_armature[vadr].tolist(), "passive_damping": model.dof_damping[vadr].tolist(),
            "control_dt": CONTROL_DT, "physics_dt": PHYSICS_DT, "decimation": DECIMATION,
            "physics": asdict(physics), "observation_history": checkpoint["args"]["hist"],
            "observation_dim": obs_dim(J), "observation_layout": layout,
            "observation_normalization": "embedded in ONNX; supply raw observations without extra scaling",
            "orientation_6d": "first two columns of R_robot.T @ R_reference, flattened row-major",
            "quaternion_order": "wxyz", "root_linear_velocity_frame": "world",
            "root_angular_velocity_frame": "body (MuJoCo free-joint qvel)",
            "action_to_target": "default_joint_pos + action_scale * raw_action",
            "actuation": (actuation if actuation is not None else
                          "MuJoCo built-in implicit PD; exact parameters recorded in this configuration"),
            "reference_loop": True, "reset_on_reference_loop": False,
            "goal_boundary": "future goal frames clamp at clip end, preserving training preprocessing",
            "playback": {"domain_randomization": False, "observation_noise": False, "auto_reset_on_fall": False},
            "training_domain_randomization": args.get("domain_randomization", asdict(robot.dr)),
            "training_sensing": asdict(robot.sensing),
            "training_command_delay": robot.command_delay,
            "onnx_validation_max_abs_error": error,
            "versions": {n: version(n) for n in ["torch", "mujoco", "mjlab", "onnx", "onnxruntime"]},
        }
        if motor_pd:
            mvadr = model.jnt_dofadr[model.actuator_trnid[actuator_ids, 0]]
            cfg.update(motor_armature=model.dof_armature[mvadr].tolist(),
                       motor_passive_damping=model.dof_damping[mvadr].tolist(),
                       motor_stiffness=cfg.pop('joint_stiffness'), motor_damping=cfg.pop('joint_damping'),
                       output_armature=cfg.pop('armature'), output_passive_damping=cfg.pop('passive_damping'),
                       action_to_target='output_target = default_joint_pos + action_scale * raw_action; '
                                        'motor_position_ctrl = closed_chain_ik(output_target)')
        (stage / "deploy.json").write_text(json.dumps(cfg, indent=2) + "\n")
        # Publish only after all files and ONNX validation are complete; restore the
        # previous generated bundle if publication fails.
        previous = Path(work) / "previous"
        if target.is_symlink():
            raise ValueError("The export destination must not be a symlink")
        if target.exists():
            target.rename(previous)
        try:
            stage.rename(target)
        except BaseException:
            if previous.exists():
                previous.rename(target)
            raise
    print(f"Bundle ready: {target / 'deploy.json'}", flush=True)
    return target / "deploy.json"


if __name__ == "__main__":
    main()
