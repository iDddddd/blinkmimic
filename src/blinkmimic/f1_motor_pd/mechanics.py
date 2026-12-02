"""Batched closed-chain IK for the eight rod-ball constraints of the F1 MJCF.

Public coordinates use policy JOINT_NAMES order. ``DRIVE_NAMES`` is the
corresponding set of *motor* joints (waist slots are left/right motors).
"""

from pathlib import Path
from typing import NamedTuple
import warp as wp
from blinkmimic.f1_linkage.core import _warp_stream_for_torch
import mujoco
import numpy as np
import torch
from blinkmimic.f1.f1_constants import JOINT_NAMES

_XML = (
    Path(__file__).resolve().parents[3]
    / "data/robots/f1_description/mjcf/f1_simple_collision_linkage_25dof.xml"
)
DRIVE_NAMES = tuple(
    {
        "waist_pitch_joint": "left_waist_motor_joint",
        "waist_roll_joint": "right_waist_motor_joint",
    }.get(n, n.replace("_joint", "_drive_joint") if "_ankle_" in n else n)
    for n in JOINT_NAMES
)
BALL_NAMES = tuple(
    side + "_" + joint
    for side in ("left", "right")
    for joint in (
        "ankle_pitch_rod_ball_joint",
        "ankle_roll_rod_a_ball_joint",
        "ankle_roll_rod_b_ball_joint",
    )
) + ("left_waist_ball_joint", "right_waist_ball_joint")


class Command(NamedTuple):
    q: torch.Tensor  # accepted output pose, shape (B,25)
    motor: torch.Tensor  # position targets in DRIVE_NAMES order
    valid: torch.Tensor  # (B,), caller holds previous valid command on False
    projected: torch.Tensor  # (B,)


class ResetState(NamedTuple):
    q: torch.Tensor
    qd: torch.Tensor
    motor: torch.Tensor
    motor_vel: torch.Tensor
    ball: torch.Tensor  # (B,8,4) local wxyz orientations, in BALL_NAMES order
    ball_vel: torch.Tensor  # (B,8,3) MuJoCo local angular velocities
    valid: torch.Tensor


class ClosedChainIK:
    """Construct once per device. command(target) returns Command; reset_state(q,qd) returns ResetState.

    waist_jacobian(q) returns B x 2 x 2 ``d motor/d output`` (left/right by
    pitch/roll); its transpose maps measured motor torques to output torques.
    """

    def __init__(self, device, dtype=torch.float32):
        if torch.device(device).type == "cuda":
            wp.init()
        m = mujoco.MjModel.from_xml_path(str(_XML))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        arr = lambda a: torch.as_tensor(np.asarray(a), device=device, dtype=dtype)

        def indices(a):
            return torch.as_tensor(a, device=device, dtype=torch.long)

        columns = [[] for _ in range(9)]
        outer, inner, motors = [], [], []
        for name in BALL_NAMES:
            rod = m.joint(name).bodyid[0]
            crank = m.body_parentid[rod]
            eq = int(np.flatnonzero(m.eq_obj1id == rod)[0])
            end = m.eq_obj2id[eq]
            mid = m.body_parentid[end]
            if m.body_parentid[mid] != m.body_parentid[crank]:
                raise ValueError(f"{name}: unsupported mechanism tree")
            # Coordinates below are in the neutral crank frame, so upper body
            # motion drops out and all eight loops share the same formula.
            C = d.xmat[crank].reshape(3, 3).T
            pivot = C @ (d.xpos[mid] - d.xpos[crank])
            delta = C @ (d.xpos[end] - d.xpos[mid])
            leaf = C @ d.xmat[end].reshape(3, 3) @ m.eq_data[eq, 3:6]
            a, b, c = [C @ d.xaxis[m.body_jntadr[body]] for body in [mid, end, crank]]
            v = m.body_pos[rod]
            L = m.eq_data[eq, :3]
            if not np.allclose(m.body_quat[rod], [1, 0, 0, 0]) or np.any(
                m.jnt_pos[m.body_jntadr[rod]]
            ):
                raise ValueError(f"{name}: non-neutral rod mount")
            for col, x in zip(
                columns,
                (
                    pivot,
                    delta,
                    leaf,
                    a,
                    b,
                    c,
                    v,
                    L,
                    m.jnt_range[m.body_jntadr[crank]]
                    if m.jnt_limited[m.body_jntadr[crank]]
                    else [-np.pi, np.pi],
                ),
            ):
                col.append(x)
            outer.append(JOINT_NAMES.index(m.joint(m.body_jntadr[mid]).name))
            inner.append(JOINT_NAMES.index(m.joint(m.body_jntadr[end]).name))
            motors.append(DRIVE_NAMES.index(m.joint(m.body_jntadr[crank]).name))
        (
            self.pivot,
            self.delta,
            self.leaf,
            self.outer_axis,
            self.inner_axis,
            self.axis,
            self.v,
            self.rod,
            self.motor_limits,
        ) = map(arr, columns)
        self.outer, self.inner, self.motor_index = map(indices, (outer, inner, motors))
        self.unique = indices([0, 1, 3, 4, 6, 7])
        self.unique_motor = self.motor_index[self.unique]
        # Two roll rods close a parallelogram; compute the commanded drive from
        # rod A and check rod B's closure at the SAME motor angle.
        self.share = indices([0, 1, 1, 3, 4, 4, 6, 7])
        self.out_groups = indices([0, 0, 1, 1, 2, 2])
        linked = [
            "left_ankle_pitch_joint",
            "left_ankle_roll_joint",
            "right_ankle_pitch_joint",
            "right_ankle_roll_joint",
            "waist_pitch_joint",
            "waist_roll_joint",
        ]
        self.linked = indices([JOINT_NAMES.index(n) for n in linked])
        self.limits = arr(
            [
                m.joint(n).range[0] if m.joint(n).range.ndim > 1 else m.joint(n).range
                for n in linked
            ]
        )
        self.v_ax = (self.v * self.axis).sum(-1, keepdim=True) * self.axis
        self.v_perp = self.v - self.v_ax
        self.v_cross = torch.linalg.cross(self.axis, self.v)
        self.rod_length = self.rod.norm(dim=-1)
        # At rest the chosen assembly branch corresponds to zero crank angle.
        # Distinct roots switch ordering around atan2's representation boundary,
        # so use the sign of the derivative at rest, not nearest angle each step.
        self.branch = torch.sign(
            ((self.pivot + self.delta + self.leaf) * self.v_cross).sum(-1)
        )
        self.branch = torch.where(self.branch == 0, 1, self.branch)
        self.wp_geom = torch.stack(
            (
                *map(arr, columns[:8]),
                torch.cat((self.motor_limits, self.branch[:, None]), -1),
            ),
            1,
        ).contiguous()

    @staticmethod
    def _rot(axis, q, x):
        axis = axis.to(q.dtype)
        x = x.to(q.dtype)
        c = q.cos()[..., None]
        s = q.sin()[..., None]
        return (
            x * c
            + torch.linalg.cross(
                axis.expand_as(x + s * axis), x.expand_as(x + s * axis)
            )
            * s
            + axis * (axis * x).sum(-1, keepdim=True) * (1 - c)
        )

    def _geometry(self, q, rods=False):
        t = self.pivot + self._rot(
            self.outer_axis,
            q[..., self.outer],
            self.delta + self._rot(self.inner_axis, q[..., self.inner], self.leaf),
        )
        a = (t * self.v_perp).sum(-1)
        b = (t * self.v_cross).sum(-1)
        h = (
            t.square().sum(-1) + self.v.square().sum(-1) - self.rod_length.square()
        ) * 0.5 - (t * self.v_ax).sum(-1)
        amplitude = torch.sqrt(a * a + b * b)
        z = h / amplitude.clamp_min(1e-12)
        # cos(m-phase)=h/R; the positive derivative branch at rest is phase-acos.
        angle = torch.atan2(b, a) - self.branch * torch.acos(z.clamp(-1, 1))
        angle = torch.atan2(angle.sin(), angle.cos())
        angle = angle[..., self.share]
        desired = self._rot(self.axis, -angle, t) - self.v
        valid = (desired.norm(dim=-1) - self.rod_length).abs() < 2e-6
        valid = (
            valid
            & (angle >= self.motor_limits[:, 0] - 2e-6)
            & (angle <= self.motor_limits[:, 1] + 2e-6)
            & torch.isfinite(angle)
        )
        valid = torch.stack(
            (valid[..., :3].all(-1), valid[..., 3:6].all(-1), valid[..., 6:].all(-1)),
            -1,
        )
        if not rods:
            return angle[..., self.unique], valid
        # Shortest rotation from each rod's zero-frame anchor to its desired
        # end point. The unconstrained twist is set consistently at reset.
        u = self.rod / self.rod_length[..., None]
        w = torch.nn.functional.normalize(desired, dim=-1)
        quat = torch.cat(
            (
                1 + (u * w).sum(-1, keepdim=True),
                torch.linalg.cross(u.to(w).expand_as(w), w),
            ),
            -1,
        )
        return (
            angle[..., self.unique],
            valid,
            torch.nn.functional.normalize(quat, dim=-1),
        )

    def command(self, target):
        safe = torch.where(torch.isfinite(target), target, 0.0)
        if safe.is_cuda and safe.dtype == torch.float32:
            q = safe.clone()
            motor = safe.clone()
            ok = torch.empty((len(q), 3), device=q.device, dtype=torch.bool)
            wp.launch(
                _project_kernel,
                dim=(len(q), 3),
                inputs=[
                    wp.from_torch(safe),
                    wp.from_torch(self.wp_geom, dtype=wp.vec3),
                    wp.from_torch(self.limits),
                    wp.from_torch(q),
                    wp.from_torch(motor),
                    wp.from_torch(ok),
                ],
                device=str(q.device),
                stream=_warp_stream_for_torch(q.device),
            )
            return Command(
                q,
                motor,
                ok.all(-1) & torch.isfinite(target).all(-1),
                (q != target).any(-1),
            )
        linked = safe[..., self.linked].clamp(self.limits[:, 0], self.limits[:, 1])
        q = safe.clone()
        q[..., self.linked] = linked
        drive, ok = self._geometry(q)
        # Independent projection along the neutral-to-target ray of each closed
        # mechanism, leaving reachable groups and all direct joints untouched.
        if q.device.type != "cpu" or not bool(ok.all()):
            lo = ok.to(q.dtype)
            hi = torch.ones_like(lo)
            for _ in range(10):
                mid = (lo + hi) * 0.5
                q[..., self.linked] = linked * mid[..., self.out_groups]
                _, good = self._geometry(q)
                lo = torch.where(good, mid, lo)
                hi = torch.where(good, hi, mid)
            q[..., self.linked] = linked * lo[..., self.out_groups]
            drive, ok = self._geometry(q)
        motor = q.clone()
        motor[..., self.unique_motor] = drive
        return Command(
            q, motor, ok.all(-1) & torch.isfinite(target).all(-1), (q != target).any(-1)
        )

    def reset_state(self, q, qd):
        cmd = self.command(q)
        qvel = torch.where((cmd.q == q) & torch.isfinite(qd), qd, 0.0)
        # Finite directional derivative is in float64, regardless of simulation
        # dtype. Compute motor speed and local ball angular velocity, respecting
        # MuJoCo's local tangent convention for ball-joint qvel.
        q0 = cmd.q.double()
        v = qvel.double()
        eps = 1e-4
        m0, ok, ball = self._geometry(q0, True)
        plus, _, bp = self._geometry(q0 + eps * v, True)
        minus, _, bm = self._geometry(q0 - eps * v, True)
        bdot = (bp - bm) / (2 * eps)
        w = 2 * (
            ball[..., :1] * bdot[..., 1:]
            - bdot[..., :1] * ball[..., 1:]
            - torch.linalg.cross(ball[..., 1:], bdot[..., 1:])
        )
        motor_vel = qvel.clone()
        motor_vel[..., self.unique_motor] = ((plus - minus) / (2 * eps)).to(q.dtype)
        return ResetState(
            cmd.q,
            qvel,
            cmd.motor,
            motor_vel,
            ball.to(q.dtype),
            w.to(q.dtype),
            cmd.valid & ok.all(-1) & torch.isfinite(qd).all(-1),
        )

    def waist_jacobian(self, q):
        # Implicit differentiation of dot(t,R(m)v)=h(t) for the two waist rods.
        # No derivatives through projection; use the instantaneous measured pose.
        p = q[..., 12:13]
        r = q[..., 13:14]
        w = slice(6, 8)
        inner = self._rot(self.inner_axis[w], r, self.leaf[w])
        x = self._rot(self.outer_axis[w], p, self.delta[w] + inner)
        t = self.pivot[w] + x
        tp = torch.linalg.cross(self.outer_axis[w].expand_as(x), x)
        tr = self._rot(
            self.outer_axis[w],
            p,
            torch.linalg.cross(self.inner_axis[w].expand_as(inner), inner),
        )
        a = (t * self.v_perp[w]).sum(-1)
        b = (t * self.v_cross[w]).sum(-1)
        h = (
            t.square().sum(-1)
            + self.v[w].square().sum(-1)
            - self.rod_length[w].square()
        ) * 0.5 - (t * self.v_ax[w]).sum(-1)
        angle = torch.atan2(b, a) - self.branch[w] * torch.acos(
            (h / (a * a + b * b).sqrt().clamp_min(1e-12)).clamp(-1, 1)
        )
        v = self._rot(self.axis[w], angle, self.v[w])
        e = t - v
        den = (e * torch.linalg.cross(self.axis[w].expand_as(v), v)).sum(-1)
        good = den.abs() > 1e-7
        deriv = (
            torch.stack(((e * tp).sum(-1), (e * tr).sum(-1)), -1)
            / torch.where(good, den, 1.0)[..., None]
        )
        return torch.where(good[..., None], deriv, 0.0)


# One GPU thread per (world, mechanism): the common valid path takes a single
# solve; only offending worlds search for a reachable target. This keeps the
# Python control loop and CUDA graphs independent of the number of bisections.


@wp.func
def _turn(a: wp.vec3, theta: float, x: wp.vec3):
    c = wp.cos(theta)
    return x * c + wp.cross(a, x) * wp.sin(theta) + a * wp.dot(a, x) * (1.0 - c)


@wp.func
def _solve_pair(g: int, p: float, r: float, geom: wp.array2d(dtype=wp.vec3)):
    first = g * 3
    count = int(3)
    outer = r
    inner = p
    if g == 2:
        count = 2
        outer = p
        inner = r
    valid = bool(True)
    one = float(0.0)
    two = float(0.0)
    for j in range(count):
        i = first + j
        v = geom[i, 6]
        axis = geom[i, 5]
        lim = geom[i, 8]
        length = wp.length(geom[i, 7])
        base = geom[i, 0]
        target = base + _turn(
            geom[i, 3], outer, geom[i, 1] + _turn(geom[i, 4], inner, geom[i, 2])
        )
        v_ax = axis * wp.dot(v, axis)
        vx = wp.cross(axis, v)
        a = wp.dot(target, v - v_ax)
        b = wp.dot(target, vx)
        h = (wp.dot(target, target) + wp.dot(v, v) - length * length) * 0.5 - wp.dot(
            target, v_ax
        )
        angle = wp.atan2(b, a) - lim[2] * wp.acos(
            wp.clamp(h / wp.max(wp.sqrt(a * a + b * b), 1.0e-12), -1.0, 1.0)
        )
        angle = wp.atan2(wp.sin(angle), wp.cos(angle))
        if j == 0:
            one = angle
        elif j == 1:
            two = angle
        else:
            angle = two
        dist = wp.length(_turn(axis, -angle, target) - v)
        valid = (
            valid
            and wp.abs(dist - length) < 2.0e-6
            and angle >= lim[0] - 2.0e-6
            and angle <= lim[1] + 2.0e-6
            and wp.isfinite(angle)
        )
    return one, two, valid


@wp.kernel
def _project_kernel(
    target: wp.array2d(dtype=float),
    geom: wp.array2d(dtype=wp.vec3),
    limits: wp.array2d(dtype=float),
    out: wp.array2d(dtype=float),
    motors: wp.array2d(dtype=float),
    good: wp.array2d(dtype=bool),
):
    i, g = wp.tid()
    idx = int(4)
    if g == 1:
        idx = 10
    if g == 2:
        idx = 12
    p = wp.clamp(target[i, idx], limits[2 * g, 0], limits[2 * g, 1])
    r = wp.clamp(target[i, idx + 1], limits[2 * g + 1, 0], limits[2 * g + 1, 1])
    a, b, ok = _solve_pair(g, p, r, geom)
    if not ok:
        lo = float(0.0)
        hi = float(1.0)
        for it in range(10):
            mid = (lo + hi) * 0.5
            x, y, usable = _solve_pair(g, p * mid, r * mid, geom)
            if usable:
                lo = mid
            else:
                hi = mid
        p = p * lo
        r = r * lo
        a, b, ok = _solve_pair(g, p, r, geom)
    out[i, idx] = p
    out[i, idx + 1] = r
    motors[i, idx] = a
    motors[i, idx + 1] = b
    good[i, g] = ok
