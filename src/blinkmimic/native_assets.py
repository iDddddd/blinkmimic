"""Build playback assets in memory; minimal exports retain only ONNX and JSON."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def actuation_values(config, key):
    """Read the resolved 25-joint vectors (accept the controller's short aliases)."""
    return config[key + "25"] if key + "25" in config else config[key]


def resolve_actuation(robot, training_args):
    """Validate task/controller identity while retaining the checkpoint's numeric settings."""
    import copy
    import math

    current = getattr(robot, "actuation", None)
    saved = training_args.get("actuation")
    if current is None:
        if saved is not None:
            raise ValueError("Checkpoint actuation snapshot does not match the selected robot")
        return None
    if current.get('type') == 'implicit_motor_pd':
        from .f1_motor_pd.snapshot import validate_playback
        validate_playback(saved, current, training_args.get("robot"))
        return copy.deepcopy(saved)
    if not isinstance(saved, dict):
        raise ValueError("Linkage checkpoint requires an args.actuation snapshot; export the matching checkpoint")
    if (saved.get("type") != "explicit_pd_linkage" or saved.get("type") != current.get("type")
            or saved.get("schema_version") != 1 or saved.get("schema_version") != current.get("schema_version")
            or saved.get("joint_names25", saved.get("joint_names")) != list(robot.joint_names)):
        raise ValueError("Checkpoint actuation snapshot type/schema/joint order does not match the robot")
    # Numeric defaults are already captured in the snapshot. Only implementation
    # sources must match, so historical profile/default changes remain deployable.
    from .f1_linkage.config import actuation_action_scale, actuation_implementation_compatible
    if actuation_action_scale(saved) != actuation_action_scale(current):
        raise ValueError("Checkpoint action scale differs from this task; restore matching ACTION_SCALE before export/playback")
    if not actuation_implementation_compatible(saved, current):
        raise ValueError("Linkage actuation source hashes differ from the checkpoint snapshot; restore compatible sources")
    for key in ("kp", "kd", "effort_limits", "armature"):
        values = saved.get(key + "25", saved.get(key))
        if (not isinstance(values, list) or len(values) != len(robot.joint_names)
                or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values)):
            raise ValueError(f"Invalid actuation snapshot {key}")
    if saved.get("delay_steps") != 0:
        raise ValueError("Native explicit linkage actuation requires zero delay")
    return copy.deepcopy(saved)


def position_actuator_mapping(model, drive_names):
    """Resolve the servos by transmission, never by output joint or XML order."""
    import mujoco
    import numpy as np

    ids = []
    for name in drive_names:
        matches = np.flatnonzero((model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                                 & (model.actuator_trnid[:, 0] == model.joint(name).id))
        if len(matches) != 1:
            raise ValueError(f'Expected one position actuator on drive {name}, found {len(matches)}')
        aid = matches[0]
        kp = model.actuator_gainprm[aid, 0]
        if (model.actuator_gaintype[aid] != mujoco.mjtGain.mjGAIN_FIXED or
                model.actuator_biastype[aid] != mujoco.mjtBias.mjBIAS_AFFINE or
                kp <= 0 or model.actuator_biasprm[aid, 1] != -kp or
                model.actuator_biasprm[aid, 2] >= 0 or model.actuator_gear[aid, 0] != 1):
            raise ValueError(f'Expected a unit-gear position actuator with PD on {name}')
        ids.append(aid)
    if len(set(ids)) != model.nu or len(ids) != model.nu:
        raise ValueError('Motor mapping must cover every position actuator exactly once')
    return np.array(ids, dtype=int)


def source_info(path, export_dir):
    path = Path(path).resolve(strict=True)
    return {"path": os.path.relpath(path, export_dir),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def configure_explicit_actuators(model, actuator_ids, joint_ids, actuation):
    """Restore torque motors from the historical controller snapshot in place."""
    import mujoco
    import numpy as np

    aids = actuator_ids
    model.actuator_gaintype[aids] = mujoco.mjtGain.mjGAIN_FIXED
    model.actuator_biastype[aids] = mujoco.mjtBias.mjBIAS_NONE
    model.actuator_dyntype[aids] = mujoco.mjtDyn.mjDYN_NONE
    model.actuator_gainprm[aids] = 0
    model.actuator_gainprm[aids, 0] = 1
    model.actuator_biasprm[aids] = 0
    model.actuator_dynprm[aids] = 0
    effort = np.asarray(actuation_values(actuation, "effort_limits"))
    model.actuator_forcerange[aids] = np.stack((-effort, effort), axis=-1)
    coupled = {name for group in actuation["groups"] for name in group["joint_names"]}
    model.actuator_forcelimited[aids] = [name not in coupled for name in actuation_values(actuation, "joint_names")]
    model.actuator_ctrllimited[aids] = False
    model.dof_armature[model.jnt_dofadr[joint_ids]] = actuation_values(actuation, "armature")


def resolve_motion(motion, robot, motion_dir=None):
    """Accept a path or an unambiguous clip name from the run's motion directory."""
    path = Path(motion).expanduser()
    if path.is_file():
        return path.resolve(strict=True)
    if path.parent != Path("."):
        raise FileNotFoundError(f"Reference motion does not exist: {path}")
    for directory in dict.fromkeys(p for p in (motion_dir, robot.motion_dir) if p):
        patterns = (robot.motion_glob,) if isinstance(robot.motion_glob, str) else robot.motion_glob
        matches = sorted({p for pattern in patterns for p in Path(directory).glob(pattern)
                          if p.name == path.name or p.stem == path.name})
        if len(matches) > 1:
            raise ValueError(f"Ambiguous reference name {motion}; pass the full path")
        if matches:
            return matches[0].resolve(strict=True)
    raise FileNotFoundError(f"Reference motion not found: {motion}")


def checkpoint_robot(name, training_args):
    """Use one robot configuration for ONNX, deployment metadata and the native scene."""
    from .chairs import with_chairs
    from .robot import get_robot
    robot = get_robot(name)
    saved = resolve_actuation(robot, training_args)
    if saved is not None and saved['type'] == 'implicit_motor_pd':
        from .f1_motor_pd.snapshot import playback_robot
        robot = playback_robot(robot, saved)
    return with_chairs(robot, training_args.get('chairs')), saved


def build_model(robot, physics=None):
    from mjlab.scene import Scene
    from mjlab.sim import MujocoCfg
    from .env import make_scene_cfg, make_sim

    model = Scene(make_scene_cfg(robot, 1), device="cpu").compile()
    (MujocoCfg(**physics) if physics is not None else make_sim(robot).mujoco).apply(model)
    model.geom_friction[:, 0] = 1.0  # nominal evaluation conditions
    return model


def _verified_source(config_path, info):
    path = (Path(config_path).parent / info["path"]).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(f"Playback source changed (checksum mismatch): {path}; export again")
    return path


def load_assets(config_path, config, motion_path=None):
    """Rebuild the scene/reference from repository sources, using recorded controls."""
    import mujoco
    import numpy as np
    from .kinematics import Kinematics
    from .motion import MotionLib
    from .rotations import mat_to_quat

    model_path = _verified_source(config_path, config["model_source"])
    from .chairs import chair_table, chair_pose
    robot, saved = checkpoint_robot(config["robot"], config["training_args"])
    explicit = config["schema_version"] == 4
    motor_pd = config['schema_version'] == 5
    current = getattr(robot, 'actuation', None) or {}
    if motor_pd != (current.get('type') == 'implicit_motor_pd'):
        raise ValueError('Closed-chain motor PD requires a schema 5 deployment and matching robot')
    if current and not (explicit or motor_pd):
        raise ValueError("Linkage playback requires schema 4 and a checkpoint actuation snapshot")
    if explicit or motor_pd:
        if saved is None or config.get("actuation") != saved:
            raise ValueError("Deployment actuation differs from the checkpoint snapshot")
    motion_path = (_verified_source(config_path, config["motion_source"]) if motion_path is None
                   else resolve_motion(motion_path, robot, config["training_args"].get("motion_dir")))
    override = motion_path != (Path(config_path).parent / config["motion_source"]["path"]).resolve()
    if not override:
        _verified_source(config_path, config["motion_source"])
    if Path(robot.mjcf_path).resolve() != model_path or list(robot.joint_names) != config["joint_names"]:
        raise ValueError("Robot model/joint order differs from the exported configuration")
    model = build_model(robot, config["physics"])
    aids = np.array([model.actuator(name).id for name in config["actuator_names"]])
    jids = np.array([model.joint(name).id for name in config["model_joint_names"]])
    vadr = model.jnt_dofadr[jids]
    if motor_pd:
        # New snapshots pin the entire plant, unlike legacy implicit bundles
        # whose numeric defaults may legitimately differ from the current ones.
        from .f1_motor_pd.mechanics import DRIVE_NAMES
        drives = ['robot/' + n for n in DRIVE_NAMES]
        if (config['motor_joint_names'] != drives or
                not np.array_equal(aids, position_actuator_mapping(model, drives))):
            raise ValueError('Deployment motor bindings differ from the checkpoint')
        if config['model_joint_names'] != ['robot/' + n for n in robot.joint_names]:
            raise ValueError('Deployment output joint order differs from the checkpoint')
        mvadr = model.jnt_dofadr[model.actuator_trnid[aids, 0]]
        for key, expected in {
            'motor_stiffness': model.actuator_gainprm[aids, 0], 'motor_damping': -model.actuator_biasprm[aids, 2],
            'motor_armature': model.dof_armature[mvadr], 'motor_passive_damping': model.dof_damping[mvadr],
            'default_joint_pos': robot.default_joint_pos_list(), 'action_scale': robot.action_scale_list(),
            'torque_limits': model.actuator_forcerange[aids],
        }.items():
            if not np.array_equal(config.get(key), expected):
                raise ValueError(f'Deployment {key} differs from the checkpoint plant')
    else:
        if not explicit:
            kp = np.asarray(config["joint_stiffness"])
            kd = np.asarray(config["joint_damping"])
            model.actuator_gainprm[aids, 0] = kp
            model.actuator_biasprm[aids, 1] = -kp
            model.actuator_biasprm[aids, 2] = -kd
        model.actuator_forcerange[aids] = config["torque_limits"]
        model.actuator_forcelimited[aids] = config["torque_limited"]
        model.actuator_ctrlrange[aids] = config["target_position_limits"]
        model.actuator_ctrllimited[aids] = config["target_position_limited"]
        model.jnt_range[jids] = config["joint_position_limits"]
        model.jnt_limited[jids] = config["joint_position_limited"]
        model.dof_armature[vadr] = config["armature"]
        model.dof_damping[vadr] = config["passive_damping"]
        if explicit:
            configure_explicit_actuators(model, aids, jids, saved)
    # Armature contributes to cached mass/inverse-weight constants. mj_forward
    # alone does not recompute these after changing compiled model parameters.
    mujoco.mj_setConst(model, mujoco.MjData(model))
    motion = MotionLib([str(motion_path)], Kinematics(robot, "cpu"), "cpu", robot.load_motion)
    if not override and motion.num_frames != config["num_frames"]:
        raise ValueError("Reference preprocessing differs from the exported configuration; export again")
    reference = dict(root_p=motion.root_p.numpy(), root_quat=mat_to_quat(motion.root_R).numpy(),
                     root_v=motion.root_v.numpy(), root_w=motion.root_w.numpy(),
                     q=motion.q.numpy(), qd=motion.qd.numpy(), body_p=motion.body_p.numpy())
    if config["schema_version"] in (3, 4, 5):
        import torch
        reference["goal"] = motion.goal(torch.arange(motion.num_frames), config["goal_frames"]).numpy()
    if robot.chairs is not None and motion_path.stem in robot.chairs:
        from .chairs import set_native_chair_size, solid_chairs
        values = chair_table(robot.chairs, [motion_path.stem], 'cpu')[0]
        set_native_chair_size(model, values[5:8].numpy() / 2)
        reference["chair_pose"] = chair_pose(values).numpy()
        reference['chair_solid'] = solid_chairs(robot.chairs)
    return model, reference
