"""Sum actual normal ground reaction forces per world at the exam's 50 Hz endpoints."""
import mujoco
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5
import numpy as np
import torch
import warp as wp


@wp.kernel
def _forces(nacon: wp.array[int], geom: wp.array[wp.vec2i], world: wp.array[int], frame: wp.array[wp.mat33],
            friction: wp.array[vec5], dim: wp.array[int], address: wp.array2d[int], force: wp.array2d[float],
            njmax: int, cone: int, group: wp.array[int], totals: wp.array2d[float]):
    i = wp.tid()
    if i >= nacon[0]:
        return
    a, b = group[geom[i][0]], group[geom[i][1]]
    side = int(-1)
    if a == -2:
        side = b
    elif b == -2:
        side = a
    if side >= 0:
        w = world[i]
        wrench = contact_force_fn(cone, frame, friction, dim, address, force, njmax, nacon, w, i, False)
        if wrench[0] > 0.0 or not wp.isfinite(wrench[0]):
            wp.atomic_add(totals, w, side, wrench[0])


class GroundSupport:
    def __init__(self, sim, device):
        self.sim = sim
        m = sim.mj_model
        torso = m.body('robot/waist_yaw_link').id  # chest above both waist axes
        pelvis = m.body('robot/pelvis').id
        self.torso_cos = wp.to_torch(sim.wp_data.xmat)[:, torso, 2, 2]
        # Non-foot robot geometry supporting any real load counts as other support.
        group = np.full(m.ngeom, -1, np.int32)
        group[m.body_rootid[m.geom_bodyid] == pelvis] = 2
        for side, name in enumerate(('left', 'right')):
            body = m.body(f'robot/{name}_ankle_roll_link').id
            which = (m.geom_bodyid == body) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
            if not which.any():
                raise ValueError(f'Missing {name} foot support geometry')
            group[which] = side
        ground = (m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE) & (m.body_weldid[m.geom_bodyid] == 0)
        if not ground.any():
            raise ValueError('Get-up exam needs static ground')
        group[ground] = -2
        self.group = wp.array(group, dtype=int, device=sim.wp_device)
        self.force = torch.zeros(sim.num_envs, 3, device=device)
        self.wp_force = wp.from_torch(self.force)

    def sample(self):
        d = self.sim.wp_data
        c = d.contact
        self.force.zero_()
        wp.launch(_forces, dim=c.geom.shape[0], inputs=[d.nacon, c.geom, c.worldid, c.frame, c.friction,
                  c.dim, c.efc_address, d.efc.force, d.njmax, int(self.sim.mj_model.opt.cone), self.group,
                  self.wp_force], device=self.sim.wp_device)
        return self.force, self.torso_cos
