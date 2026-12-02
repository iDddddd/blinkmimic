"""Independent 25-DoF F1 task with explicit PD and virtual motor linkages."""

from dataclasses import replace

from mjlab.actuator import BuiltinMotorActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg

from blinkmimic.dr import DomainRandCfg
from blinkmimic.f1.f1_constants import DEFAULT_JOINT_POS, JOINT_NAMES, JOINT_ACTUATOR_PARAMS, REPO, SPEC as IMPLICIT_SPEC, get_spec
from .config import get_actuation_config

LINKED_JOINTS = {"waist_pitch_joint", "waist_roll_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint"}


class _TorqueEntityCfg(EntityCfg):
    def build(self) -> Entity:
        entity = super().build()
        # BuiltinMotor adds finite placeholders; virtual linkage transmission can
        # amplify joint torque, so only the controller's motor-space limit applies.
        for actuator in entity.spec.actuators:
            if actuator.name in LINKED_JOINTS:
                actuator.forcelimited = False
                actuator.ctrllimited = False
        return entity


def get_robot_cfg() -> EntityCfg:
    actuators = tuple(
        BuiltinMotorActuatorCfg(target_names_expr=(name,), effort_limit=JOINT_ACTUATOR_PARAMS[name].effort_limit,
                                armature=JOINT_ACTUATOR_PARAMS[name].armature)
        for name in JOINT_NAMES
    )
    return _TorqueEntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(0., 0., .9), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.}),
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=.9),
    )


SPEC = replace(IMPLICIT_SPEC, name="f1_25dof_linkage", robot_cfg=get_robot_cfg,
               motion_dir=str(REPO / "data/motions/seed_f1_npz"), motion_glob="*.npz", actuation=get_actuation_config(),
               dr=DomainRandCfg(startup_mass_range=(.8, 1.2), joint_offset={".*": .05}, joint_offset_startup=True,
                                joint_coulomb_range=(0., .2), joint_viscous_range=(0., .02),
                                push_interval_s=(1., 3.), push_velocity=(.5, .5, .2, .52, .52, .78)))
