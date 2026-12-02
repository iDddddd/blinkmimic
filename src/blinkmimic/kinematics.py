"""Differentiable forward kinematics of the robot in torch, built from its MJCF.

The same FK computes tracked-body poses and velocities for the reference motion, for logged
simulator states, and for world-model predictions, so the analytic reward head matches the
reward the simulator transitions are labeled with.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from .robot import RobotSpec
from .rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat


class Kinematics:
    def __init__(self, robot: RobotSpec, device: str):
        m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        self.device = device
        self.tracking_profile = robot.tracking_profile
        self.tracked_bodies = robot.tracked_bodies
        self.joint_names = robot.joint_names
        self.contact_z = robot.contact_z
        tracked = robot.tracked_bodies
        jname_to_idx = {n: i for i, n in enumerate(robot.joint_names)}
        # moving bodies in tree order (mujoco orders parents before children)
        bodies, parent, joint_idx, axes, offs_p, offs_R = [], [], [], [], [], []
        mj_to_local = {}
        # The closed-chain robot has auxiliary motor/rod branches that are not
        # policy coordinates. Its tracked links all lie on the output-joint tree.
        active_tree = None
        if (robot.actuation or {}).get('type') == 'implicit_motor_pd':
            active_tree = set()
            for bid in [m.body(n).id for n in tracked] + [m.joint(n).bodyid[0] for n in robot.joint_names]:
                while bid and bid not in active_tree:
                    active_tree.add(bid)
                    bid = m.body_parentid[bid]
        for b in range(1, m.nbody):
            if active_tree is not None and b not in active_tree:
                continue
            name = m.body(b).name
            fixed = m.body_jntnum[b] == 0
            if fixed and name not in tracked:
                continue  # fold fixed intermediate links into the next moving body's transform
            jid = m.body_jntadr[b]
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            off_p, off_q = m.body_pos[b].copy(), m.body_quat[b].copy()
            if not fixed and m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1)
                joint_idx.append(-1)
            else:
                pb = m.body_parentid[b]
                while pb not in mj_to_local:
                    if pb == 0:
                        raise RuntimeError(f"no floating-base ancestor for {name}")
                    # Child pose relative to its nearest moving ancestor. F1's
                    # shoulders have fixed scapula links between active joints.
                    pos, quat = np.empty(3), np.empty(4)
                    mujoco.mju_mulPose(pos, quat, m.body_pos[pb], m.body_quat[pb], off_p, off_q)
                    off_p, off_q = pos, quat
                    pb = m.body_parentid[pb]
                parent.append(mj_to_local[pb])
                joint_idx.append(-1 if fixed else jname_to_idx[m.joint(jid).name])
            axes.append(np.zeros(3) if fixed else m.jnt_axis[jid].copy())
            offs_p.append(off_p)
            offs_R.append(off_q)
        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=device))
        self.tracked_idx = [bodies.index(n) for n in tracked]
        self.num_bodies = len(bodies)
        # joint limits (in joint_names order)
        lo, hi = np.zeros(robot.num_joints), np.zeros(robot.num_joints)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        """Tracked-body world positions, rotations, linear (link-origin) and angular velocities.

        Args:
            p, R, v, w: root position (B,3), rotation (B,3,3), world lin/ang velocity (B,3).
            q, qd: joint positions/velocities (B,J) in joint_names order.
        """
        P, Rs, V, W = [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + mv3(Rp, self.off_p[i])
            R_off = mm3(Rp, self.off_R[i])
            Ri = R_off if j < 0 else mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
            axis_w = mv3(R_off, self.axes[i])
            wi = W[par] if j < 0 else W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )
