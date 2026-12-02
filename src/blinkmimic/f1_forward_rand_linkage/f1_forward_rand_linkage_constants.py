"""Forward randomized rewards and sensing with the standard explicit F1 plant.

The legacy f1_forward_rand spec stays available for historical implicit-PD checkpoints.
"""
from dataclasses import replace

from blinkmimic.f1_forward_rand.f1_forward_rand_constants import SPEC as FORWARD
from blinkmimic.f1_linkage.f1_linkage_constants import SPEC as LINKAGE


def get_robot_cfg():
    cfg = LINKAGE.robot_cfg()
    return replace(cfg,
        init_state=replace(cfg.init_state, joint_pos=dict(FORWARD.default_joint_pos)),
        articulation=replace(cfg.articulation, soft_joint_pos_limit_factor=1.))


SPEC = replace(FORWARD, name='f1_forward_rand_linkage',
    mjcf_path=LINKAGE.mjcf_path, robot_cfg=get_robot_cfg,
    actuation=LINKAGE.actuation, command_delay=None,
    tracking_profile='forward_randomized_linkage_v1')
