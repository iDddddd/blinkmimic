"""Ground touchdown cost from adjacent physics samples, before impact slows the foot.

MuJoCo step() leaves contact/Cartesian velocity buffers at the *pre-integration*
time. Sample them after each step, then forward() once at the control boundary
for the final endpoint: five samples label all four 5 ms transitions. Seed the
first sample every control interval, including resets; never invent an airborne
previous state. Cost is the sum over feet, averaged over physics transitions.
"""
import math

import mujoco
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

from .motion import CONTROL_DT


DEFAULTS = dict(foot_landing_weight=0., foot_landing_speed_std=.5, foot_landing_force_threshold=1.)


def foot_landing_config(args):
    return {key: args.get(key, default) for key, default in DEFAULTS.items()}


def validate_foot_landing_resume(saved, cfg):
    old = foot_landing_config(saved)
    current = {key: getattr(cfg, key) for key in DEFAULTS}
    if old['foot_landing_weight'] == current['foot_landing_weight'] == 0:
        return
    if old != current:
        raise ValueError('Foot-landing reward differs from checkpoint; start a new run')


def foot_landing_reward(cost, weight):
    # cost is averaged over four physics transitions, so this equals dt_physics * sum.
    return -CONTROL_DT * weight * cost


@wp.kernel
def _landing_contacts(nacon: wp.array[int], geom: wp.array[wp.vec2i], world: wp.array[int],
                      pos: wp.array[wp.vec3], frame: wp.array[wp.mat33], friction: wp.array[vec5],
                      dim: wp.array[int], address: wp.array2d[int], force: wp.array2d[float],
                      njmax: int, cone: int, grounds: wp.array[int], sides: wp.array[int],
                      body: wp.array[int], xpos: wp.array2d[wp.vec3], xmat: wp.array2d[wp.mat33],
                      prev_rot: wp.array2d[wp.mat33], prev_v: wp.array2d[wp.vec3],
                      prev_w: wp.array2d[wp.vec3], totals: wp.array3d[float]):
    i = wp.tid()
    if i >= nacon[0]:
        return
    g0, g1 = geom[i][0], geom[i][1]
    foot = int(-1)
    if grounds[g0] != 0 and sides[g1] >= 0:
        foot = g1
    elif grounds[g1] != 0 and sides[g0] >= 0:
        foot = g0
    if foot < 0:
        return
    w, side, b = world[i], sides[foot], body[foot]
    f = contact_force_fn(cone, frame, friction, dim, address, force, njmax, nacon, w, i, False)
    if f[0] <= 0.0:
        return
    # Locate this contact's material point on the foot, then evaluate that same
    # point's velocity at the preceding sample, including angular velocity.
    local = wp.transpose(xmat[w, b]) * (pos[i] - xpos[w, b])
    v = prev_v[w, side] + wp.cross(prev_w[w, side], prev_rot[w, side] * local)
    wp.atomic_add(totals, w, side, 0, f[0])
    wp.atomic_add(totals, w, side, 1, wp.dot(v, v))
    wp.atomic_add(totals, w, side, 2, 1.0)


@wp.kernel
def _snapshot_feet(bodies: wp.array[int], roots: wp.array[int], xpos: wp.array2d[wp.vec3],
                   xmat: wp.array2d[wp.mat33], cvel: wp.array2d[wp.spatial_vector],
                   com: wp.array2d[wp.vec3], prev_rot: wp.array2d[wp.mat33],
                   prev_v: wp.array2d[wp.vec3], prev_w: wp.array2d[wp.vec3]):
    w, side = wp.tid()
    b = bodies[side]
    angular = wp.spatial_top(cvel[w, b])
    prev_rot[w, side] = xmat[w, b]
    prev_w[w, side] = angular
    # MuJoCo cvel's linear component is measured at the subtree COM.
    prev_v[w, side] = (wp.spatial_bottom(cvel[w, b])
                      + wp.cross(angular, xpos[w, b] - com[w, roots[b]]))


class FootLandingContacts:
    def __init__(self, sim, device, speed_std=.5, force_threshold=1.):
        if not math.isfinite(speed_std) or speed_std <= 0:
            raise ValueError('foot landing speed std must be finite and positive')
        if not math.isfinite(force_threshold) or force_threshold < 0:
            raise ValueError('foot landing force threshold must be finite and nonnegative')
        self.sim, self.speed_std, self.force_threshold = sim, speed_std, force_threshold
        m = sim.mj_model
        bodies = [m.body(f'robot/{side}_ankle_roll_link').id for side in ('left', 'right')]
        sides = np.full(m.ngeom, -1, dtype=np.int32)
        for side, b in enumerate(bodies):
            selected = (m.geom_bodyid == b) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
            if not selected.any():
                raise ValueError('foot landing requires collision geoms on each ankle-roll link')
            sides[selected] = side
        grounds = ((m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
                   & (m.body_weldid[m.geom_bodyid] == 0)).astype(np.int32)
        if not grounds.any():
            raise ValueError('foot landing requires a static ground plane')
        self.sides = wp.array(sides, device=sim.wp_device)
        self.grounds = wp.array(grounds, device=sim.wp_device)
        self.bodies = wp.array(bodies, dtype=int, device=sim.wp_device)
        shape = (sim.num_envs, 2)
        self.prev_rot = wp.zeros(shape, dtype=wp.mat33, device=sim.wp_device)
        self.prev_v = wp.zeros(shape, dtype=wp.vec3, device=sim.wp_device)
        self.prev_w = wp.zeros(shape, dtype=wp.vec3, device=sim.wp_device)
        self.contact = torch.zeros(shape, dtype=torch.bool, device=device)
        self.totals = torch.zeros(*shape, 3, device=device)
        self.totals_wp = wp.from_torch(self.totals)
        self.accumulated = torch.zeros(sim.num_envs, device=device)
        self.events = torch.zeros_like(self.accumulated)
        self.speed2_sum = torch.zeros_like(self.accumulated)

    def begin(self):
        self.accumulated.zero_()
        self.events.zero_()
        self.speed2_sum.zero_()

    def sample(self, *, seed=False):
        d, m = self.sim.wp_data, self.sim.wp_model
        c = d.contact
        self.totals.zero_()
        wp.launch(_landing_contacts, dim=c.geom.shape[0], inputs=[d.nacon, c.geom, c.worldid,
                  c.pos, c.frame, c.friction, c.dim, c.efc_address, d.efc.force, d.njmax,
                  int(self.sim.mj_model.opt.cone), self.grounds, self.sides, m.geom_bodyid,
                  d.xpos, d.xmat, self.prev_rot, self.prev_v, self.prev_w, self.totals_wp],
                  device=self.sim.wp_device)
        contact = self.totals[..., 0] > self.force_threshold
        if not seed:
            touchdown = ~self.contact & contact
            speed2 = self.totals[..., 1] / self.totals[..., 2].clamp_min(1.)
            self.accumulated.add_(torch.where(touchdown, -torch.expm1(-speed2 / self.speed_std**2), 0.).sum(-1))
            self.events.add_(touchdown.sum(-1))
            self.speed2_sum.add_(torch.where(touchdown, speed2, 0.).sum(-1))
        self.contact.copy_(contact)
        wp.launch(_snapshot_feet, dim=self.contact.shape, inputs=[self.bodies, m.body_rootid,
                  d.xpos, d.xmat, d.cvel, d.subtree_com, self.prev_rot, self.prev_v, self.prev_w],
                  device=self.sim.wp_device)

    def cost(self, substeps):
        return self.accumulated / substeps
