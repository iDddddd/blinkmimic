"""Nominal forward task physics and rewards with the F1 randomization ranges."""
from dataclasses import replace
from blinkmimic.dr import DomainRandCfg
from blinkmimic.sensing import SensingCfg
from blinkmimic.f1_forward_nominal.f1_forward_nominal_constants import SPEC as BASE
from blinkmimic.f1.f1_constants import JOINT_NAMES, LINKAGE_ACTUATOR_GROUPS

linked = {n for g in LINKAGE_ACTUATOR_GROUPS for n in g['joint_names']}
upper = [n for n in JOINT_NAMES if any(p in n for p in ('shoulder', 'elbow', 'wrist'))]
COMMAND_DELAY = dict(joint_names=list(JOINT_NAMES), delay_step_range=[0, 4],
    delay_groups=[
        dict(name='lower_body', joint_names=[n for n in JOINT_NAMES if n not in linked and n not in upper]),
        dict(name='upper_body', joint_names=upper),
        *[dict(name=g['name'], joint_names=list(g['joint_names'])) for g in LINKAGE_ACTUATOR_GROUPS]])

SPEC = replace(BASE, name='f1_forward_rand', tracking_profile='forward_randomized_v1',
    command_delay=COMMAND_DELAY,
    dr=DomainRandCfg(friction_range=(.3, 1.2), startup_mass_range=(.8, 1.2),
        joint_offset={'.*': .05}, joint_offset_startup=True,
        joint_coulomb_range=(0., .2), joint_viscous_range=(0., .02),
        push_interval_s=(1., 3.), push_velocity=(.5, .5, .2, .52, .52, .78)),
    com_range=((-0.025, .025), (-.05, .05), (-.05, .05)), sensing=SensingCfg())
