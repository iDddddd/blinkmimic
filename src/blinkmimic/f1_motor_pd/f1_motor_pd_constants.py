"""F1 closed chains with native position servos on the actual drive hinges."""

from dataclasses import dataclass, replace
import hashlib

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg, EntityArticulationInfoCfg

from blinkmimic.f1.f1_constants import (
    JOINT_NAMES,
    REPO,
)
from blinkmimic.f1_linkage.f1_linkage_constants import SPEC as BASE
from .mechanics import DRIVE_NAMES

MJCF = REPO / "data/robots/f1_description/mjcf/f1_simple_collision_linkage_25dof.xml"


@dataclass(frozen=True)
class MotorParameters:
    kp: float
    kd: float
    effort_limit: float
    velocity_limit: float  # rated shaft speed (metadata, not a velocity clamp)
    armature: float
    frictionloss: float
    default_joint_pos: float = 0.0  # output coordinates, rad
    action_scale: float = 0.5


# Keys are policy joint names; motor properties apply to the corresponding DRIVE_NAMES slot.
F1_JOINT_PARAMETERS = {}
for side in ("left", "right"):
    for axis, params in {
        "hip_roll": MotorParameters(60, 2, 60, 13.09, .0117, 1.),
        "hip_pitch": MotorParameters(60, 2, 60, 13.09, .0117, 1.),
        "hip_yaw": MotorParameters(50, 2, 36, 13.614, .0077, .56),
        "knee": MotorParameters(60, 2, 60, 13.09, .0117, 1.),
        "ankle_pitch": MotorParameters(50, 2, 60, 13.09, .0117, 1.),
        "ankle_roll": MotorParameters(50, 2, 15, 15.708, .00291, .45),
        "shoulder_pitch": MotorParameters(30, 1, 15, 15.708, .00291, .45),
        "shoulder_roll": MotorParameters(30, 1, 15, 15.708, .00291, .45,
                                        -1.26 if side == "left" else 1.26),
        "shoulder_yaw": MotorParameters(30, 1, 6, 12.566, .0012, .35),
        "elbow": MotorParameters(30, 1, 6, 12.566, .0012, .35),
        "wrist_pitch": MotorParameters(3, .3, 3, 16.441, .0012, .35),
    }.items():
        F1_JOINT_PARAMETERS[f"{side}_{axis}_joint"] = params
F1_JOINT_PARAMETERS.update({
    "waist_pitch_joint": MotorParameters(50, 2, 28, 15.708, .00291, .45),
    "waist_roll_joint": MotorParameters(50, 2, 20, 15.708, .00291, .45),
    "waist_yaw_joint": MotorParameters(50, 2, 36, 13.614, .0077, .56),
})


# Override only the physical servos; the waist output-axis reward scales stay in the joint table.
F1_LINKAGE_MOTOR_PARAMETERS = {
    "waist_left":  dict(kp=40., kd=1.5, effort_limit=15., velocity_limit=9.42),
    "waist_right": dict(kp=40., kd=1.5, effort_limit=15., velocity_limit=9.42),
    "ankle_left":  dict(kp=50., kd=2., effort_limit=60., velocity_limit=13.09),
    "ankle_right": dict(kp=50., kd=2., effort_limit=60., velocity_limit=13.09),
}
_LINKAGE_DRIVES = {
    "waist_left": "left_waist_motor_joint", "waist_right": "right_waist_motor_joint",
    "ankle_left": "left_ankle_pitch_drive_joint", "ankle_right": "right_ankle_pitch_drive_joint",
}


def _motor_config():
    settings = [F1_JOINT_PARAMETERS[n] for n in JOINT_NAMES]
    for key, overrides in F1_LINKAGE_MOTOR_PARAMETERS.items():
        i = DRIVE_NAMES.index(_LINKAGE_DRIVES[key])
        settings[i] = replace(settings[i], **overrides)
    sources = [
        MJCF,
        REPO / "src/blinkmimic/f1_motor_pd/mechanics.py",
        REPO / "src/blinkmimic/f1_motor_pd/runtime.py",
        REPO / "src/blinkmimic/f1_motor_pd/f1_motor_pd_constants.py",
        REPO / "src/blinkmimic/f1_linkage/delay.py",
    ]
    return dict(
        type="implicit_motor_pd",
        schema_version=2,
        mapping_version=1,
        joint_names25=list(JOINT_NAMES),
        motor_names25=list(DRIVE_NAMES),
        action_scale25=[p.action_scale for p in settings],
        default_joint_pos25=[p.default_joint_pos for p in settings],
        kp25=[p.kp for p in settings],
        kd25=[p.kd for p in settings],
        effort_limits25=[p.effort_limit for p in settings],
        armature25=[p.armature for p in settings],
        frictionloss25=[p.frictionloss for p in settings],
        velocity_limits25=[p.velocity_limit for p in settings],
        waist_axis_limits=[
            F1_JOINT_PARAMETERS[n].effort_limit
            for n in ("waist_pitch_joint", "waist_roll_joint")
        ],
        physics_dt=0.005,
        control_dt=0.02,
        delay_steps=0,
        delay_step_range=BASE.actuation["delay_step_range"],
        delay_groups=BASE.actuation["delay_groups"],
        source_hashes={
            str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
    )


ACTUATION = _motor_config()


def get_spec():
    spec = mujoco.MjSpec.from_file(str(MJCF))
    spec.nuser_jnt = -1
    # The assembled scene owns the timestep (make_sim), not the attached entity.
    spec.option.timestep = mujoco.MjOption().timestep
    for joint, drive, speed in zip(JOINT_NAMES, DRIVE_NAMES, ACTUATION["velocity_limits25"], strict=True):
        spec.joint(drive).userdata = [speed]
        if joint != drive:
            # The rotor and its Coulomb loss now live on the driven shaft only.
            spec.joint(joint).armature = 0.
            spec.joint(joint).frictionloss = 0.
    for a in list(spec.actuators):
        spec.delete(a)
    for geom in list(spec.worldbody.geoms):
        if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(geom)
    # mjlab's default keyframe builder assumes a scalar qpos per non-free
    # joint. Assemble the neutral key with one unit quaternion per rod ball.
    qpos = [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0]
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_BALL:
            qpos.extend((1.0, 0.0, 0.0, 0.0))
        elif j.type != mujoco.mjtJoint.mjJNT_FREE:
            qpos.append(F1_JOINT_PARAMETERS[j.name].default_joint_pos
                        if j.name in F1_JOINT_PARAMETERS else 0.0)
    spec.add_key(name="init_state", qpos=qpos, ctrl=ACTUATION["default_joint_pos25"])
    return spec


def get_robot_cfg():
    a = ACTUATION
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(name,),
            stiffness=a["kp25"][i],
            damping=a["kd25"][i],
            effort_limit=a["effort_limits25"][i],
            armature=a["armature25"][i],
            frictionloss=a["frictionloss25"][i],
        )
        for i, name in enumerate(DRIVE_NAMES)
    )
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.9), joint_pos=None),
        articulation=EntityArticulationInfoCfg(
            actuators=actuators, soft_joint_pos_limit_factor=0.9
        ),
    )


SPEC = replace(
    BASE,
    name="f1_25dof_motor_pd",
    robot_cfg=get_robot_cfg,
    mjcf_path=str(MJCF),
    actuation=ACTUATION,
    default_joint_pos={n: p.default_joint_pos for n, p in F1_JOINT_PARAMETERS.items()},
    action_scale={n: p.action_scale for n, p in F1_JOINT_PARAMETERS.items()},
    # Absolute 0..0.2 Nm reset sampling would erase the per-motor friction table.
    dr=replace(BASE.dr, joint_coulomb_range=None),
)
