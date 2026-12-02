"""Reconstruct historical native position servos for export and playback only."""
from dataclasses import replace
from functools import partial
import math
import re

import mujoco


_PARAMETER_SOURCE = 'src/blinkmimic/f1_motor_pd/f1_motor_pd_constants.py'
# This producer predates explicit neutral positions and shaft friction in snapshots.
_V1_PRODUCER = '236bcaea9f715b6f211e24e43630a24ae47f99b7d374c3034724a4e2d10f71f4'


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_playback(saved, current, robot_name):
    if (robot_name != 'f1_25dof_motor_pd' or not isinstance(saved, dict)
            or saved.get('schema_version') not in (1, 2)):
        raise ValueError('Missing or unsupported closed-chain motor PD checkpoint snapshot')
    for key in ('type', 'mapping_version', 'motor_names25', 'joint_names25',
                'physics_dt', 'control_dt', 'delay_steps'):
        if saved.get(key) != current[key]:
            raise ValueError(f'Motor PD checkpoint {key} differs from the playback model')
    hashes = saved.get('source_hashes')
    if (not isinstance(hashes, dict) or hashes.keys() != current['source_hashes'].keys()
            or any(hashes[k] != h for k, h in current['source_hashes'].items() if k != _PARAMETER_SOURCE)
            or not re.fullmatch('[0-9a-f]{64}', str(hashes.get(_PARAMETER_SOURCE)))):
        raise ValueError('Motor PD checkpoint model or controller source hashes differ')
    keys = ['kp25', 'kd25', 'effort_limits25', 'velocity_limits25', 'armature25', 'action_scale25']
    if saved['schema_version'] == 1:
        waist = saved.get('passive_waist_armature')
        if (hashes[_PARAMETER_SOURCE] != _V1_PRODUCER or 'default_joint_pos25' in saved
                or 'frictionloss25' in saved or not isinstance(waist, dict)
                or waist.keys() != {'waist_pitch_joint', 'waist_roll_joint'}
                or any(not _number(v) or v < 0 for v in waist.values())):
            raise ValueError('Unsupported legacy motor PD plant')
    else:
        keys.extend(('default_joint_pos25', 'frictionloss25'))
    for key in keys:
        values = saved.get(key)
        if (not isinstance(values, list) or len(values) != len(current['motor_names25'])
                or any(not _number(v) or (key != 'default_joint_pos25' and v < 0)
                       or (key in ('kp25', 'kd25', 'action_scale25', 'effort_limits25', 'velocity_limits25') and v == 0)
                       for v in values)):
            raise ValueError(f'Invalid motor PD snapshot {key}')


def _spec(robot, saved, neutral):
    # Start from the verified MJCF: v1 leaves XML shaft friction and passive axes intact.
    spec = mujoco.MjSpec.from_file(robot.mjcf_path)
    spec.option.timestep = mujoco.MjOption().timestep
    if saved['schema_version'] == 1:
        for name, armature in saved['passive_waist_armature'].items():
            spec.joint(name).armature = armature
    else:
        spec.nuser_jnt = -1
        for joint, drive, speed in zip(robot.joint_names, saved['motor_names25'], saved['velocity_limits25'], strict=True):
            spec.joint(drive).userdata = [speed]
            if joint != drive:
                spec.joint(joint).armature = spec.joint(joint).frictionloss = 0.
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for geom in list(spec.worldbody.geoms):
        if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(geom)
    qpos = [0., 0., .9, 1., 0., 0., 0.]
    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_BALL:
            qpos.extend((1., 0., 0., 0.))
        elif joint.type != mujoco.mjtJoint.mjJNT_FREE:
            qpos.append(neutral.get(joint.name, 0.))
    spec.add_key(name='init_state', qpos=qpos, ctrl=list(neutral.values()))
    return spec


def playback_robot(robot, saved):
    if saved == robot.actuation:
        return robot
    neutral = dict(zip(robot.joint_names, saved.get('default_joint_pos25', [0.] * robot.num_joints), strict=True))
    friction = saved.get('frictionloss25', [None] * robot.num_joints)

    def robot_cfg():
        cfg = robot.robot_cfg()
        actuators = []
        for i, actuator in enumerate(cfg.articulation.actuators):
            if actuator.target_names_expr != (saved['motor_names25'][i],):
                raise ValueError('Motor PD actuator order differs from checkpoint')
            actuators.append(replace(actuator, stiffness=saved['kp25'][i], damping=saved['kd25'][i],
                                     effort_limit=saved['effort_limits25'][i], armature=saved['armature25'][i],
                                     frictionloss=friction[i]))
        return replace(cfg, spec_fn=partial(_spec, robot, saved, neutral),
                       articulation=replace(cfg.articulation, actuators=tuple(actuators)))

    return replace(robot, robot_cfg=robot_cfg, actuation=saved, default_joint_pos=neutral,
                   action_scale=dict(zip(robot.joint_names, saved['action_scale25'], strict=True)))
