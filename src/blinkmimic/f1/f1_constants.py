"""F1 25-DoF LAFAN1 tracking with the robolab_h_pd actuator parameters.

The source MJCF retains its geometry and self-collisions. Its floor and torque
motors are replaced by mjlab's terrain and implicit position actuators. Velocity
limits are recorded in joint user[0]; MuJoCo implicit PD has no hard speed limit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from blinkmimic.robot import MotionArrays, RobotSpec
from .motion_io import load_npz_motion

REPO = Path(__file__).resolve().parents[3]
MJCF_PATH = str(REPO / "data/robots/f1_description/mjcf/f1_simple_collision_25dof.xml")
MOTION_DIR = str(REPO / "data/motions/lafan1_f1")

# CSV manifest order, also the depth-first joint order in the 25-DoF MJCF.
JOINT_NAMES = (
    "left_hip_roll_joint", "left_hip_pitch_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_roll_joint", "right_hip_pitch_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_pitch_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_pitch_joint",
)


# Central edit point for both f1_25dof and f1_25dof_linkage.
# These preserve the previous robolab_h_pd defaults; no external profile is read.
@dataclass(frozen=True)
class JointActuatorParams:
    kp: float                 # Nm/rad, joint-space proportional gain
    kd: float                 # Nm*s/rad, joint-space derivative gain
    effort_limit: float       # Nm
    velocity_limit: float     # rad/s (metadata for implicit PD)
    armature: float            # kg*m^2, joint-side rotor inertia


# Joint name                                      Kp    Kd  torque   speed   armature
JOINT_ACTUATOR_PARAMS = {
    "left_hip_roll_joint": JointActuatorParams(60.0, 2.0, 60.0, 15.708, 0.037284),
    "left_hip_pitch_joint": JointActuatorParams(60.0, 2.0, 60.0, 15.708, 0.037284),
    "left_hip_yaw_joint": JointActuatorParams(50.0, 2.0, 36.0, 16.755, 0.029188),
    "left_knee_joint": JointActuatorParams(60.0, 2.0, 60.0, 15.708, 0.037284),
    "left_ankle_pitch_joint": JointActuatorParams(60.0, 2.0, 60.0, 15.708, 0.02674),
    "left_ankle_roll_joint": JointActuatorParams(20.0, 1.0, 15.0, 18.85, 0.009972),
    "right_hip_roll_joint": JointActuatorParams(60.0, 2.0, 60.0, 15.708, 0.037284),
    "right_hip_pitch_joint": JointActuatorParams(60.0, 2.0, 60.0, 15.708, 0.037284),
    "right_hip_yaw_joint": JointActuatorParams(50.0, 2.0, 36.0, 16.755, 0.029188),
    "right_knee_joint": JointActuatorParams(60.0, 2.0, 60.0, 15.708, 0.037284),
    "right_ankle_pitch_joint": JointActuatorParams(40.0, 1.5, 36.0, 16.5, 0.02674),
    "right_ankle_roll_joint": JointActuatorParams(20.0, 1.0, 15.0, 18.85, 0.009972),
    "waist_pitch_joint": JointActuatorParams(40.0, 1.5, 15.0, 9.42, 0.019944),
    "waist_roll_joint": JointActuatorParams(40.0, 1.5, 10.0, 13.07, 0.019944),
    "waist_yaw_joint": JointActuatorParams(50.0, 2.0, 36.0, 16.755, 0.029188),
    "left_shoulder_pitch_joint": JointActuatorParams(20.0, 1.0, 15.0, 18.85, 0.009972),
    "left_shoulder_roll_joint": JointActuatorParams(20.0, 1.0, 15.0, 18.85, 0.009972),
    "left_shoulder_yaw_joint": JointActuatorParams(10.0, 0.5, 6.0, 15.184, 0.005113),
    "left_elbow_joint": JointActuatorParams(10.0, 0.5, 6.0, 15.184, 0.005113),
    "left_wrist_pitch_joint": JointActuatorParams(10.0, 0.5, 6.0, 15.184, 0.005113),
    "right_shoulder_pitch_joint": JointActuatorParams(20.0, 1.0, 15.0, 18.85, 0.009972),
    "right_shoulder_roll_joint": JointActuatorParams(20.0, 1.0, 15.0, 18.85, 0.009972),
    "right_shoulder_yaw_joint": JointActuatorParams(10.0, 0.5, 6.0, 15.184, 0.005113),
    "right_elbow_joint": JointActuatorParams(10.0, 0.5, 6.0, 15.184, 0.005113),
    "right_wrist_pitch_joint": JointActuatorParams(10.0, 0.5, 6.0, 15.184, 0.005113),
}
ACTION_SCALE = 0.5  # rad per unit policy action

# f1_25dof_linkage overrides the following four joint-space PD outputs with
# motor-space PD and transmission mapping. Edit the motor gains/limits here.
# In particular, waist roll's motor limit differs from its direct joint limit.
LINKAGE_ACTUATOR_GROUPS = (
    {
        "name": "waist", "kind": "waist",
        "joint_names": ["waist_pitch_joint", "waist_roll_joint"],
        "kp": [20.0, 20.0], "kd": [1.0, 1.0],
        "effort_limits": [15.0, 15.0], "velocity_limits": [9.42, 9.42],
    },
    {
        "name": "left_ankle", "kind": "ankle",
        "joint_names": ["left_ankle_pitch_joint"],
        "kp": [40.0], "kd": [1.5],
        "effort_limits": [36.0], "velocity_limits": [16.5],
    },
    {
        "name": "right_ankle", "kind": "ankle",
        "joint_names": ["right_ankle_pitch_joint"],
        "kp": [40.0], "kd": [1.5],
        "effort_limits": [36.0], "velocity_limits": [16.5],
    },
)

if set(JOINT_ACTUATOR_PARAMS) != set(JOINT_NAMES):
    raise ValueError("Actuator parameters must cover exactly the 25 F1 active joints")

TRACKED_BODIES = (
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "waist_yaw_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_pitch_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_pitch_link",
)
DEFAULT_JOINT_POS = {".*": 0.0}


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(MJCF_PATH)
    # Let the scene infer user-field capacity from joint data when attaching the
    # entity; explicit child capacity conflicts with the scene's automatic size.
    spec.nuser_jnt = -1
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for geom in list(spec.worldbody.geoms):
        if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(geom)
    for joint in spec.joints:
        if joint.name in JOINT_ACTUATOR_PARAMS:
            joint.userdata = [JOINT_ACTUATOR_PARAMS[joint.name].velocity_limit]
    return spec


def get_robot_cfg() -> EntityCfg:
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(name,), stiffness=p.kp, damping=p.kd,
            effort_limit=p.effort_limit, armature=p.armature,
        )
        for name in JOINT_NAMES for p in (JOINT_ACTUATOR_PARAMS[name],)
    )
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.9), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}),
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=0.9),
    )


def load_lafan1_csv(path: str) -> MotionArrays:
    """30 Hz: root xyz, root quaternion xyzw, 25 angles in JOINT_NAMES order."""
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    if raw.shape[0] < 2 or raw.shape[1] != 32 or not np.isfinite(raw).all():
        raise ValueError(f"{path}: expected at least 2 finite rows and 32 columns for F1 25-DoF")
    return raw[:, :3], raw[:, [6, 3, 4, 5]], raw[:, 7:], 30.0


def load_motion(path: str) -> MotionArrays:
    if Path(path).suffix.lower() == ".npz":
        return load_npz_motion(path, JOINT_NAMES)
    return load_lafan1_csv(path)


SPEC = RobotSpec(
    name="f1_25dof", mjcf_path=MJCF_PATH, joint_names=JOINT_NAMES,
    tracked_bodies=TRACKED_BODIES, default_joint_pos=DEFAULT_JOINT_POS,
    action_scale={name: ACTION_SCALE for name in JOINT_NAMES},
    com_body="waist_yaw_link",
    com_range=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
    robot_cfg=get_robot_cfg, motion_dir=MOTION_DIR, motion_glob=("*.csv", "*.npz"), load_motion=load_motion,
    foot_bodies=("left_ankle_roll_link", "right_ankle_roll_link"),
    # Flat-foot support puts the ankle origin at .0515 m; leave a 1.5 cm contact margin.
    contact_z=0.0665,
    # The F1 "shoulder_yaw" axis is Y; its elbow axis is Z (opposite elbow ranges).
    mirror_signs={f"{side}_{joint}_joint": sign for side in ("left", "right")
                  for joint, sign in (("shoulder_yaw", 1.0), ("elbow", -1.0))},
    njmax=1000, nconmax=256,
)


# Frozen implicit-PD control experiment: AMP_mjlab forward_yaml_nominal1000,
# model_999.pt (2026-11-12). Values come from that run's saved env.yaml.
FORWARD_NOMINAL_ACTUATOR_PARAMS = dict(zip(JOINT_NAMES, (
    JointActuatorParams(60,2,60,13.09,.037284), JointActuatorParams(60,2,60,13.09,.037284),
    JointActuatorParams(50,2,36,13.614,.029188), JointActuatorParams(60,2,60,13.09,.037284),
    JointActuatorParams(50,2,36,13.614,.029188), JointActuatorParams(50,2,15,15.708,.009972),
    JointActuatorParams(60,2,60,13.09,.037284), JointActuatorParams(60,2,60,13.09,.037284),
    JointActuatorParams(50,2,36,13.614,.029188), JointActuatorParams(60,2,60,13.09,.037284),
    JointActuatorParams(50,2,36,13.614,.029188), JointActuatorParams(50,2,15,15.708,.009972),
    JointActuatorParams(50,2,28,15.708,.009972), JointActuatorParams(50,2,20,15.708,.009972),
    JointActuatorParams(50,2,36,13.614,.029188),
    JointActuatorParams(30,1,15,15.708,.009972), JointActuatorParams(30,1,15,15.708,.009972),
    JointActuatorParams(30,1,6,12.566,.005113), JointActuatorParams(30,1,6,12.566,.005113),
    JointActuatorParams(3,.3,6,12.566,.005113),
    JointActuatorParams(30,1,15,15.708,.009972), JointActuatorParams(30,1,15,15.708,.009972),
    JointActuatorParams(30,1,6,12.566,.005113), JointActuatorParams(30,1,6,12.566,.005113),
    JointActuatorParams(3,.3,6,12.566,.005113),
), strict=True))
