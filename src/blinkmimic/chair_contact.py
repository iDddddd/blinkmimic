"""Actual ankle-to-chair force contacts, counted once per side per control step."""
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

from .motion import CONTROL_DT


def ankle_chair_reward(count, weight):
    return -CONTROL_DT * weight * count


def seat_slide_reward(cost, weight):
    return -CONTROL_DT * weight * cost


@wp.kernel
def _mark_contacts(nacon: wp.array[int], geom: wp.array[wp.vec2i], world: wp.array[int],
                   frame: wp.array[wp.mat33], friction: wp.array[vec5], dim: wp.array[int],
                   address: wp.array2d[int], force: wp.array2d[float], njmax: int, cone: int,
                   seat: int, sides: wp.array[int], threshold: float, hits: wp.array2d[float]):
    i = wp.tid()
    if i >= nacon[0]:
        return
    g0, g1 = geom[i][0], geom[i][1]
    other = int(-1)
    if g0 == seat:
        other = g1
    elif g1 == seat:
        other = g0
    if other < 0:
        return
    side = sides[other]
    if side < 0:
        return
    w = world[i]
    f = contact_force_fn(cone, frame, friction, dim, address, force, njmax, nacon, w, i, False)
    if wp.length(wp.vec3(f[0], f[1], f[2])) > threshold:
        wp.atomic_max(hits, w, side, 1.0)


class AnkleChairContacts:
    def __init__(self, sim, device):
        model = sim.mj_model
        self.seat = model.geom('chair/seat_collision').id
        side = np.full(model.ngeom, -1, dtype=np.int32)
        for i, prefix in enumerate(('left', 'right')):
            bodies = {model.body(f'robot/{prefix}_ankle_{axis}_link').id for axis in ('pitch', 'roll')}
            for g in range(model.ngeom):
                if model.geom_bodyid[g] in bodies:
                    side[g] = i
        self.sides = wp.array(side, device=sim.wp_device)
        self.hits = torch.zeros(sim.num_envs, 2, device=device)
        self.hits_wp = wp.from_torch(self.hits)
        self.sim = sim

    def begin(self):
        self.hits.zero_()

    def update(self):
        sim = self.sim
        d, m = sim.wp_data, sim.wp_model
        c = d.contact
        wp.launch(_mark_contacts, dim=c.geom.shape[0], inputs=[d.nacon, c.geom, c.worldid,
                  c.frame, c.friction, c.dim, c.efc_address, d.efc.force, d.njmax, int(sim.mj_model.opt.cone),
                  self.seat, self.sides, 1.0, self.hits_wp], device=sim.wp_device)

    def count(self):
        return self.hits.sum(-1)


@wp.func
def _point_velocity(cvel: wp.spatial_vector, offset: wp.vec3):
    return wp.spatial_bottom(cvel) + wp.cross(wp.spatial_top(cvel), offset)


@wp.kernel
def _seat_slip(nacon: wp.array[int], geom: wp.array[wp.vec2i], world: wp.array[int],
               pos: wp.array[wp.vec3], frame: wp.array[wp.mat33], friction: wp.array[vec5],
               dim: wp.array[int], address: wp.array2d[int], force: wp.array2d[float],
               njmax: int, cone: int, seat: int, butt0: int, butt1: int,
               geom_body: wp.array[int], body_root: wp.array[int],
               geom_pos: wp.array2d[wp.vec3], geom_mat: wp.array2d[wp.mat33],
               cvel: wp.array2d[wp.spatial_vector], com: wp.array2d[wp.vec3],
               totals: wp.array2d[float]):
    i = wp.tid()
    if i >= nacon[0]:
        return
    g0, g1 = geom[i][0], geom[i][1]
    other = int(-1)
    direction = float(1.0)
    if g0 == seat:
        other = g1
    elif g1 == seat:
        other = g0
        direction = -1.0
    if other != butt0 and other != butt1:
        return
    w = world[i]
    up = geom_mat[w, seat] * wp.vec3(0.0, 0.0, 1.0)
    normal = direction * wp.vec3(frame[i][0, 0], frame[i][0, 1], frame[i][0, 2])
    # Exclude the vertical sides and underside for both solid and thin seats.
    if wp.dot(normal, up) < 0.95 or wp.dot(pos[i] - geom_pos[w, seat], up) <= 0.0:
        return
    f = contact_force_fn(cone, frame, friction, dim, address, force, njmax, nacon, w, i, False)
    if f[0] <= 1.0:
        return
    b, s = geom_body[other], geom_body[seat]
    v = (_point_velocity(cvel[w, b], pos[i] - com[w, body_root[b]])
         - _point_velocity(cvel[w, s], pos[i] - com[w, body_root[s]]))
    tangent = v - wp.dot(v, up) * up
    wp.atomic_add(totals, w, 0, f[0] * wp.dot(tangent, tangent))
    wp.atomic_add(totals, w, 1, f[0])


class SeatSlideContacts:
    """Force-weighted top-contact slip, sampled once per physical substep.

    Cost is 1-exp(-mean(v_tangent^2)/0.1^2), zero without support.
    Contact-point velocities include rotation and the seat's own velocity.
    Each substep contributes one bounded cost irrespective of contact count.
    """

    def __init__(self, sim, device):
        model = sim.mj_model
        self.seat = model.geom('chair/seat_collision').id
        self.butt = [model.geom(f'robot/pelvis_collision_{i:02d}').id for i in range(2)]
        self.sim = sim
        self.totals = torch.zeros(sim.num_envs, 2, device=device)
        self.totals_wp = wp.from_torch(self.totals)
        self.accumulated = torch.zeros(sim.num_envs, device=device)

    def begin(self):
        self.accumulated.zero_()

    def update(self):
        sim = self.sim
        d, m = sim.wp_data, sim.wp_model
        c = d.contact
        self.totals.zero_()
        wp.launch(_seat_slip, dim=c.geom.shape[0], inputs=[d.nacon, c.geom, c.worldid,
                  c.pos, c.frame, c.friction, c.dim, c.efc_address, d.efc.force,
                  d.njmax, int(sim.mj_model.opt.cone), self.seat, *self.butt,
                  m.geom_bodyid, m.body_rootid, d.geom_xpos, d.geom_xmat,
                  d.cvel, d.subtree_com, self.totals_wp], device=sim.wp_device)
        speed2 = self.totals[:, 0] / self.totals[:, 1].clamp_min(1.0)
        self.accumulated.add_(-torch.expm1(-speed2 / .01))

    def cost(self, substeps):
        return self.accumulated / substeps
