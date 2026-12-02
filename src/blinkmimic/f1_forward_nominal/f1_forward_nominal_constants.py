"""Single-motion, nominal implicit-PD forward tracking control experiment."""
from dataclasses import replace
import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg, EntityArticulationInfoCfg
from blinkmimic.dr import DomainRandCfg
from blinkmimic.sensing import SensingCfg
from blinkmimic.f1.f1_constants import (SPEC as BASE, REPO, JOINT_NAMES,
                                       FORWARD_NOMINAL_ACTUATOR_PARAMS as PARAMS)

MJCF_PATH = str(REPO / 'data/robots/f1_description/mjcf/f1_forward_nominal.xml')
DEFAULT_Q = {n: (-1.26 if n == 'left_shoulder_roll_joint' else
                1.26 if n == 'right_shoulder_roll_joint' else 0.0) for n in JOINT_NAMES}
TRACKED = ('pelvis','left_hip_roll_link','left_knee_link','left_ankle_roll_link',
           'right_hip_roll_link','right_knee_link','right_ankle_roll_link',
           'left_shoulder_roll_link','left_elbow_link','left_wrist_roll_link',
           'right_shoulder_roll_link','right_elbow_link','right_wrist_roll_link','waist_yaw_link')


def get_spec():
    s = mujoco.MjSpec.from_file(MJCF_PATH)
    s.nuser_jnt = -1
    for j in s.joints:
        if j.name in PARAMS:
            j.userdata = [PARAMS[j.name].velocity_limit]
    return s


def get_robot_cfg():
    acts = tuple(BuiltinPositionActuatorCfg(target_names_expr=(n,), stiffness=p.kp,
                 damping=p.kd, effort_limit=p.effort_limit, armature=p.armature,
                 frictionloss=.3) for n,p in PARAMS.items())
    return EntityCfg(spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(0,0,.9),joint_pos=DEFAULT_Q,joint_vel={'.*':0.}),
        articulation=EntityArticulationInfoCfg(actuators=acts,soft_joint_pos_limit_factor=1.))

SPEC = replace(BASE, name='f1_forward_nominal', mjcf_path=MJCF_PATH,
    robot_cfg=get_robot_cfg, default_joint_pos=DEFAULT_Q, tracked_bodies=TRACKED,
    motion_dir=str(REPO/'data/motions/seed_f1_npz'), motion_glob=('walk_forward_035.npz',),
    dr=DomainRandCfg(friction_range=(1.,1.),joint_offset={},
        reset_pos=(0.,)*3,reset_rot=(0.,)*3,reset_lin_vel=(0.,)*3,
        reset_ang_vel=(0.,)*3,reset_joint_pos=0.), com_range=((0.,0.),)*3,
    sensing=SensingCfg(noise_joint_pos=0.,noise_joint_vel=0.,noise_ang_vel=0.,
                       noise_gravity=0.,noise_ref_ori=0.),
    njmax=1500,nconmax=256,tracking_profile='forward_nominal_v1')
