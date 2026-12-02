"""Per-motion seats; clips absent from the config have no seat interaction."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg

from .rotations import yaw_mat

CHAIR_CONTEXT_DIM = 8  # world seat-top xyz, heading cos/sin, full depth/width/thickness


def validate_chairs(config):
    if not isinstance(config, dict) or not config:
        raise ValueError("chairs.json must map motion names to chair configurations")
    result = copy.deepcopy(config)
    sizes = set()
    modes = set()
    for name, chair in result.items():
        if not isinstance(name, str) or not isinstance(chair, dict):
            raise ValueError("Invalid chair name or parameters")
        mode = chair.get('geometry', 'seat')  # old checkpoint snapshots remain replayable
        if mode not in ('seat', 'solid'):
            raise ValueError('Chair geometry must be seat or solid')
        modes.add(mode)
        try:
            xy = chair["seat_center_xy"]
            values = [*xy, *(chair[k] for k in ("seat_height", "yaw_deg", "seat_depth", "seat_width", "seat_thickness"))]
            valid = len(xy) == 2 and all(math.isfinite(x) for x in values)
            valid &= all(chair[k] > 0 for k in ("seat_height", "seat_depth", "seat_width", "seat_thickness"))
            valid &= chair["seat_height"] > chair["seat_thickness"]
            if "seat_height_range" in chair:
                bounds = chair["seat_height_range"]
                valid &= (len(bounds) == 2 and all(math.isfinite(x) for x in bounds)
                          and chair["seat_thickness"] < bounds[0] <= bounds[1])
            if "seat_distance_range" in chair:
                bounds = chair["seat_distance_range"]
                valid &= (len(bounds) == 2 and all(math.isfinite(x) for x in bounds)
                          and 0 < bounds[0] <= bounds[1])
            if 'seat_thickness_min' in chair:
                minimum = chair['seat_thickness_min']
                lowest = min(chair['seat_height'], chair.get('seat_height_range', [chair['seat_height']])[0])
                valid &= mode == 'solid' and math.isfinite(minimum) and 0 < minimum <= lowest
        except (KeyError, TypeError):
            valid = False
        if not valid:
            raise ValueError(f"{name}: chair geometry must be complete, finite and positive")
        sizes.add(tuple(chair[k] for k in ("seat_depth", "seat_width", "seat_thickness")))
    if any("seat_distance_range" in c for c in result.values()) and not all(
            "seat_distance_range" in c for c in result.values()):
        raise ValueError("Chair distance ranges must be specified for every clip")
    if len(modes) != 1:
        raise ValueError('All configured chairs must share the geometry mode')
    if len(sizes) != 1:
        raise ValueError("All clips must share seat dimensions; position, height and yaw may differ")
    if len({c.get('seat_thickness_min') for c in result.values()}) != 1:
        raise ValueError('All chairs must share the thickness randomization lower bound')
    return result


def load_chairs(motion_dir):
    path = Path(motion_dir) / "chairs.json"
    return validate_chairs(json.loads(path.read_text())) if path.exists() else None


def with_chairs(robot, config):
    return replace(robot, chairs=validate_chairs(config) if config is not None else None)


def solid_chairs(config):
    return config is not None and next(iter(config.values())).get('geometry', 'seat') == 'solid'


def with_chair_geometry(robot, geometry):
    if robot.chairs is None:
        return robot
    config = copy.deepcopy(robot.chairs)
    for c in config.values():
        if geometry == 'seat':
            c.pop('geometry', None)
        else:
            c['geometry'] = geometry
    return with_chairs(robot, config)


def with_chair_height_range(robot, bounds):
    """CLI override; retain calibrated heights for nominal evaluation/playback."""
    if bounds is None:
        return robot
    if robot.chairs is None:
        raise ValueError("--chair_height_range requires chairs.json in the motion directory")
    config = copy.deepcopy(robot.chairs)
    for c in config.values():
        c["seat_height_range"] = list(bounds)
    return with_chairs(robot, config)


def with_chair_thickness_min(robot, minimum):
    """Uniform thickness from minimum to the sampled seat-top height at reset."""
    if minimum is None:
        return robot
    if robot.chairs is None:
        raise ValueError('--chair_thickness_min requires chairs.json')
    config = copy.deepcopy(robot.chairs)
    for c in config.values():
        c['seat_thickness_min'] = minimum
    return with_chairs(robot, config)


def sample_chair_thickness(values, minimum):
    out = values.clone()
    thickness = minimum + torch.rand_like(out[:, 2]) * (out[:, 2] - minimum)
    out[:, 7] = torch.where(out[:, 5] > 0, thickness, 0.)
    return out


def with_chair_distance_range(robot, bounds):
    """Configure standing-reference leg clearance, without moving nominal chairs."""
    if bounds is None:
        return robot
    if robot.chairs is None:
        raise ValueError("--chair_distance_range requires chairs.json in the motion directory")
    config = copy.deepcopy(robot.chairs)
    for c in config.values():
        c["seat_distance_range"] = list(bounds)
    return with_chairs(robot, config)


def chair_height_ranges(config, names, device):
    if not any("seat_height_range" in config.get(n, {}) for n in names):
        return None
    return torch.tensor([config[n].get("seat_height_range", [config[n]["seat_height"]] * 2)
                         if n in config else [0., 0.] for n in names], dtype=torch.float32, device=device)


def _reference_collision_geometry(robot, motion, model):
    """Projected reference qpos and enclosing collision spheres (CPU setup only)."""
    from .rotations import mat_to_quat
    seat = model.geom("chair/seat_collision").id
    gids = np.array([i for i in range(model.ngeom) if model.geom(i).name.startswith("robot/")
                     and ((model.geom_contype[i] & model.geom_conaffinity[seat]) or
                          (model.geom_conaffinity[i] & model.geom_contype[seat]))], dtype=int)
    radii = model.geom_rbound[gids]
    if len(gids) == 0 or not np.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError("Cannot certify randomized-chair resets with unbounded collision geometry")
    jids = [model.joint("robot/" + n).id for n in robot.joint_names]
    qadr = model.jnt_qposadr[jids]
    q = motion.q.detach().cpu().clone()
    qd = motion.qd.detach().cpu().clone()
    limited = model.jnt_limited[jids].astype(bool)
    q[:, limited] = q[:, limited].clamp(torch.tensor(model.jnt_range[jids][limited, 0]),
                                      torch.tensor(model.jnt_range[jids][limited, 1])).float()
    closed_state = None
    if (robot.actuation or {}).get('type') == 'implicit_motor_pd':
        from .f1_motor_pd.mechanics import BALL_NAMES, DRIVE_NAMES, ClosedChainIK
        closed_state = ClosedChainIK('cpu').reset_state(q, qd)
        if not closed_state.valid.all():
            raise ValueError('Cannot certify chair resets with invalid closed-chain reference states')
        q = closed_state.q
    elif robot.actuation is not None:
        from .f1_linkage.controller import LinkageController
        controller = LinkageController(robot.actuation, len(q), "cpu", randomize_delay=False)
        q, _ = controller.reset(q, qd)
    root = motion.root_p.detach().cpu().numpy()
    quat = mat_to_quat(motion.root_R).detach().cpu().numpy()
    qpos = np.tile(model.qpos0, (motion.num_frames, 1))
    qpos[:, :3], qpos[:, 3:7], qpos[:, qadr] = root, quat, q.numpy()
    if closed_state is not None:
        motor = [model.joint('robot/' + name).qposadr[0] for name in DRIVE_NAMES]
        balls = np.array([model.joint('robot/' + name).qposadr[0] for name in BALL_NAMES])[:, None] + np.arange(4)
        qpos[:, motor] = closed_state.motor.numpy()
        qpos[:, balls] = closed_state.ball.numpy()
    centers = np.empty((motion.num_frames, len(gids), 3), dtype=np.float32)
    data = mujoco.MjData(model)
    for f in range(motion.num_frames):
        data.qpos[:] = qpos[f]
        mujoco.mj_kinematics(model, data)
        centers[f] = data.geom_xpos[gids]
    return qpos, centers, radii.copy()


def _chair_height_intervals(centers, radii, values):
    """Unsafe seat-top intervals for collision spheres and arbitrary seat XY/yaw."""
    delta = centers[..., :2] - values[:, None, :2]
    c, sn = values[:, None, 3], values[:, None, 4]
    local = torch.stack((delta[..., 0] * c + delta[..., 1] * sn,
                         -delta[..., 0] * sn + delta[..., 1] * c), -1)
    distance_sq = (local.abs() - values[:, None, 5:7] / 2 - .003).clamp(min=0).square().sum(-1)
    overlap = (distance_sq <= radii.square()) & (values[:, None, 5] > 0)
    extent = (radii.square() - distance_sq).clamp(min=0).sqrt()
    lo = torch.where(overlap, centers[..., 2] - extent - .003, float("inf"))
    hi = torch.where(overlap, centers[..., 2] + extent + values[:, None, 7] + .003, -float("inf"))
    solid = (values[:, None, 7] == values[:, None, 2]) & (values[:, None, 5] > 0)
    # A ground-to-top block remains obstructing every height above the sphere's
    # lowest point. A thin seat can instead pass completely above it.
    solid_overlap = overlap & (centers[..., 2] + extent + .003 >= 0)
    lo = torch.where(solid & ~solid_overlap, float('inf'), lo)
    hi = torch.where(solid, torch.where(solid_overlap, float('inf'), -float('inf')), hi)
    return torch.stack((lo, hi), -1)


def chair_reset_height_intervals(robot, motion, model, device):
    """Cache conservative unsafe height intervals at each clip's nominal XY."""
    _, centers, radii = _reference_collision_geometry(robot, motion, model)
    centers = torch.tensor(centers, device=device)
    radii = torch.tensor(radii, dtype=torch.float32, device=device)
    values = chair_table(robot.chairs, motion.names, device)[motion.clip_id.to(device)]
    intervals = _chair_height_intervals(centers, radii, values)
    ranges = chair_height_ranges(robot.chairs, motion.names, device)
    if ranges is None:
        nominal = chair_table(robot.chairs, motion.names, device)[:, 2]
        ranges = torch.stack((nominal, nominal), -1)
    first = intervals[motion.clip_start.to(device)]
    unsafe = ((ranges[:, None, 1] >= first[..., 0]) & (ranges[:, None, 0] <= first[..., 1])).any(-1)
    if unsafe.any():
        names = [n for n, bad in zip(motion.names, unsafe.tolist()) if bad]
        raise ValueError(f"First reference frame is not certified clear for chair height range: {names}")
    return intervals


def chair_table(config, motion_names, device):
    """Zero dimensions (an all-zero row) denote a clip without a chair."""
    rows = []
    for name in motion_names:
        if name not in config:
            rows.append([0.] * CHAIR_CONTEXT_DIM)
            continue
        c = config[name]
        yaw = math.radians(c["yaw_deg"])
        rows.append([*c["seat_center_xy"], c["seat_height"], math.cos(yaw), math.sin(yaw),
                     c["seat_depth"], c["seat_width"],
                     c['seat_height'] if c.get('geometry') == 'solid' else c['seat_thickness']])
    return torch.tensor(rows, dtype=torch.float32, device=device)


def chair_pose(values):
    """Convert seat-top context to the center pose of the collision box (wxyz)."""
    p = values[..., :3].clone()
    p[..., 2] -= values[..., 7] / 2
    # Keep one shared scene topology while disabling seat interactions per world.
    parked = torch.zeros_like(p)
    parked[..., 2] = -5.
    p = torch.where(values[..., 5:6] > 0, p, parked)
    half_yaw = torch.atan2(values[..., 4], values[..., 3]) / 2
    zeros = torch.zeros_like(half_yaw)
    return torch.cat((p, torch.stack((half_yaw.cos(), zeros, zeros, half_yaw.sin()), -1)), -1)


def relative_chair_context(S, xi, chair_slice):
    """Re-anchor world seat context on every actual or imagined state, preserving differentiability."""
    if chair_slice is None:
        return xi
    c = xi[..., chair_slice]
    Ht = yaw_mat(S[1]).transpose(-1, -2)
    p = (Ht @ (c[..., :3] - S[0]).unsqueeze(-1)).squeeze(-1)
    heading = torch.cat((c[..., 3:5], torch.zeros_like(c[..., 3:4])), -1)
    heading = (Ht @ heading.unsqueeze(-1)).squeeze(-1)[..., :2]
    relative = torch.cat((p, heading, c[..., 5:]), -1)
    relative = torch.where(c[..., 5:6] > 0, relative, torch.zeros_like(relative))
    return torch.cat((xi[..., :chair_slice.start], relative, xi[..., chair_slice.stop:]), -1)


def chair_body_xml(config, prefix=""):
    c = next(iter(validate_chairs(config).values()))
    depth, width, thickness = (c[k] for k in ("seat_depth", "seat_width", "seat_thickness"))
    if solid_chairs(config):
        thickness = c['seat_height']
    return f'''<body name="{prefix}seat" mocap="true" pos="0 0 -5">
      <geom name="{prefix}seat_collision" type="box" size="{depth / 2} {width / 2} {thickness / 2}"
            contype="1" conaffinity="1" friction="1 .005 .0001" margin="0"
            rgba=".12 .42 .64 1" group="0"/>
    </body>'''


def make_chair_cfg(config):
    body_xml = chair_body_xml(config)

    def spec_fn():
        return mujoco.MjSpec.from_string(f"<mujoco><worldbody>{body_xml}</worldbody></mujoco>")

    return EntityCfg(spec_fn=spec_fn, init_state=EntityCfg.InitialStateCfg(pos=(0., 0., -5.)))


def set_native_chair(model, data, config, motion_name):
    if config is None:
        return
    values = chair_table(config, [motion_name], "cpu")
    pose = chair_pose(values)[0].numpy()
    if motion_name in config:
        set_native_chair_size(model, values[0, 5:8].numpy() / 2)
    mocap_id = model.body("chair/seat").mocapid[0]
    data.mocap_pos[mocap_id] = pose[:3]
    data.mocap_quat[mocap_id] = pose[3:]


def set_native_chair_size(model, half_size):
    """Update both the box and broadphase bounds after a playback height change."""
    gid = model.geom('chair/seat_collision').id
    model.geom_size[gid] = half_size
    model.geom_rbound[gid] = np.linalg.norm(half_size)
    model.geom_aabb[gid, :3] = 0.
    model.geom_aabb[gid, 3:] = half_size


def native_chair_contacts(model, data):
    """Geometric contact distances; negative means penetration (not contact force)."""
    seat = model.geom("chair/seat_collision").id
    rows = []
    for contact in data.contact:
        if seat not in contact.geom:
            continue
        other = int(contact.geom[1] if contact.geom[0] == seat else contact.geom[0])
        rows.append({"geom": model.geom(other).name, "distance_m": float(contact.dist),
                     "position": contact.pos.copy().tolist()})
    return rows
