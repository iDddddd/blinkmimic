"""Explicit support geometry and unilateral contact-force allocation for F1."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import mujoco
import osqp
from scipy import sparse

from .lie_dynamics import LieModel, ground_gaps


def sole_targets(local_points, local_toe, toe_anchor, yaw):
    """Flat sole anchors preserving the toe location and the specified foot yaw."""
    from scipy.spatial.transform import Rotation

    return (
        Rotation.from_euler("z", yaw).apply(np.asarray(local_points) - local_toe)
        + toe_anchor
    )


def joint_stop_guard(q, qvel, lower, upper, margin=0.02):
    """Measured-state soft stop torque; callers must apply motor bounds afterward."""
    low = np.asarray(lower) + margin
    high = np.asarray(upper) - margin
    correction = 250.0 * (np.clip(q, low, high) - q)
    correction -= 8.0 * np.where(
        q > high, np.maximum(qvel, 0.0), np.where(q < low, np.minimum(qvel, 0.0), 0.0)
    )
    return correction


def wrench_matrix(points):
    blocks = []
    for x, y, z in np.asarray(points):
        blocks.append(
            np.vstack([np.eye(3), [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]])
        )
    return np.concatenate(blocks, axis=1)


def solve_forces(
    required,
    jacobian,
    limits,
    *,
    motor_map=None,
    weights=None,
    mu=1.0,
    normal_caps=None,
    enforce_limits=True,
):
    """Solve hard six-DoF base balance; no base slack/actuator is available."""
    h = np.asarray(required)
    J = np.asarray(jacobian)
    n = len(limits)
    count = J.shape[1] // 3
    if count == 0:
        return dict(feasible=False, status="no contacts")
    T = np.eye(n) if motor_map is None else motor_map
    W = np.diag((np.ones(n) if weights is None else weights) / np.asarray(limits) ** 2)
    A = T @ J[6:]
    b = T @ h[6:]
    P = 2 * (A.T @ W @ A + np.eye(3 * count) * 1e-7)
    linear = -2 * A.T @ W @ b
    rows = [J[:6]]
    lower = [h[:6]]
    upper = [h[:6]]
    if enforce_limits:
        rows.append(A)
        lower.append(b - limits)
        upper.append(b + limits)
    # MuJoCo pyramidal condim=3 cone on the horizontal plane (tangents y,-x).
    # A box with mu/sqrt(2) bounds would exceed this diamond diagonally.
    friction = np.zeros((5 * count, 3 * count))
    friction_lower = np.full(5 * count, -np.inf)
    u = np.zeros(5 * count)
    caps = np.full(count, np.inf) if normal_caps is None else normal_caps
    for i in range(count):
        friction[5 * i : 5 * i + 5, 3 * i : 3 * i + 3] = [
            [1, 1, -mu],
            [-1, 1, -mu],
            [1, -1, -mu],
            [-1, -1, -mu],
            [0, 0, 1],
        ]
        friction_lower[5 * i + 4] = 0.0
        u[5 * i + 4] = caps[i]
    rows.append(friction)
    lower.append(friction_lower)
    upper.append(u)
    C = sparse.csc_matrix(np.vstack(rows))
    lo = np.concatenate(lower)
    hi = np.concatenate(upper)
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.csc_matrix(P),
        q=linear,
        A=C,
        l=lo,
        u=hi,
        verbose=False,
        eps_abs=1e-6,
        eps_rel=1e-6,
        max_iter=20000,
        polishing=True,
    )
    result = solver.solve(raise_error=False)
    if result.info.status_val not in (1, 2):
        return dict(feasible=False, status=result.info.status)
    forces = result.x
    tau = h[6:] - J[6:] @ forces
    residual = h[:6] - J[:6] @ forces
    violation = float(
        max(
            np.max(np.maximum(lo - C @ forces, 0)),
            np.max(np.maximum(C @ forces - hi, 0)),
        )
    )
    return dict(
        feasible=violation < 1e-3,
        status=result.info.status,
        forces=forces.reshape(-1, 3),
        joint_torque=tau,
        motor_torque=T @ tau,
        base_residual=residual,
        constraint_violation=violation,
        objective=float(result.info.obj_val),
    )


def overlap_schedule(lead="left"):
    if lead not in ("left", "right"):
        raise ValueError("lead must be left or right")
    other = "right" if lead == "left" else "left"
    hands = ["left_hand", "right_hand"]
    knees = ["left_knee", "right_knee"]
    return [
        dict(name="hands_knees", supports=hands + knees),
        dict(name=lead + "_knee_release", supports=hands + [other + "_knee"]),
        dict(
            name=lead + "_foot_land", supports=hands + [other + "_knee", lead + "_foot"]
        ),
        dict(name=other + "_knee_release", supports=hands + [lead + "_foot"]),
        dict(name=other + "_foot_land", supports=hands + ["left_foot", "right_foot"]),
        dict(name="hands_release", supports=["left_foot", "right_foot"]),
        dict(name="stand", supports=["left_foot", "right_foot"]),
    ]


def solve_acceleration(
    mass,
    bias,
    jacobian,
    desired,
    contact_acc,
    limits,
    *,
    motor_map=None,
    mu=1.0,
    acceleration_weights=None,
    acceleration_bounds=None,
):
    """Whole-body inverse dynamics QP; only returned joint torque is actuated.

    Contact accelerations are soft tasks. Floating-base dynamics, friction and
    motor limits are hard constraints. With no contact the base must free-fall.
    """
    M = np.asarray(mass)
    h = np.asarray(bias)
    J = np.asarray(jacobian)
    nv = len(h)
    nf = len(J)
    n = nv - 6
    size = nv + nf
    T = np.eye(n) if motor_map is None else motor_map
    weights = np.ones(nv) if acceleration_weights is None else acceleration_weights
    task = np.zeros((nv, size))
    task[:, :nv] = np.diag(np.sqrt(weights))
    contact = np.zeros((nf, size))
    contact[:, :nv] = J * 20.0
    A = np.vstack([task, contact])
    b = np.r_[np.sqrt(weights) * desired, contact_acc * 20.0]
    P = 2 * (A.T @ A + np.diag(np.r_[np.full(nv, 1e-6), np.full(nf, 1e-5)]))
    objective = -2 * A.T @ b
    dynamics = np.column_stack([M, -J.T])
    motor = T @ dynamics[6:]
    motor_bias = T @ h[6:]
    rows = [dynamics[:6], motor]
    lower = [-h[:6], -limits - motor_bias]
    upper = [-h[:6], limits - motor_bias]
    if acceleration_bounds is not None:
        rows.append(np.column_stack([np.eye(nv), np.zeros((nv, nf))]))
        lower.append(np.asarray(acceleration_bounds[0]))
        upper.append(np.asarray(acceleration_bounds[1]))
    if nf:
        friction = np.zeros((nf // 3 * 5, size))
        lo = np.full(nf // 3 * 5, -np.inf)
        hi = np.zeros(nf // 3 * 5)
        for i in range(nf // 3):
            friction[5 * i : 5 * i + 5, nv + 3 * i : nv + 3 * i + 3] = [
                [1, 1, -mu],
                [-1, 1, -mu],
                [1, -1, -mu],
                [-1, -1, -mu],
                [0, 0, 1],
            ]
            lo[5 * i + 4] = 0.0
            hi[5 * i + 4] = np.inf
        rows.append(friction)
        lower.append(lo)
        upper.append(hi)
    C = sparse.csc_matrix(np.vstack(rows))
    lo = np.concatenate(lower)
    hi = np.concatenate(upper)
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.csc_matrix(P),
        q=objective,
        A=C,
        l=lo,
        u=hi,
        verbose=False,
        eps_abs=1e-5,
        eps_rel=1e-6,
        max_iter=5000,
        polishing=True,
    )
    sol = solver.solve(raise_error=False)
    if sol.info.status_val not in (1, 2):
        return dict(feasible=False, status=sol.info.status)
    violation = float(
        max(
            np.max(np.maximum(lo - C @ sol.x, 0)), np.max(np.maximum(C @ sol.x - hi, 0))
        )
    )
    tau = dynamics @ sol.x + h
    return dict(
        feasible=violation < 1e-3,
        status=sol.info.status,
        qacc=sol.x[:nv],
        forces=sol.x[nv:].reshape(-1, 3),
        joint_torque=tau[6:],
        motor_torque=T @ tau[6:],
        base_residual=tau[:6],
        constraint_violation=violation,
    )


@dataclass
class Patch:
    name: str
    body: int
    points: np.ndarray
    radii: np.ndarray | None = None


class ContactModel(LieModel):
    def __init__(self, hand_support="corner"):
        super().__init__()
        m = self.model
        self.patches = {}
        for side in ("left", "right"):
            foot = m.body("robot/" + side + "_ankle_roll_link").id
            points = np.array(
                [
                    m.geom_pos[
                        m.geom(f"robot/{side}_ankle_roll_link_collision_{i:02d}").id
                    ]
                    for i in (0, 7, 13, 20)
                ]
            )
            self.patches[side + "_foot"] = Patch(
                side + "_foot", foot, points, np.full(4, 0.005)
            )
            toe = m.geom_pos[m.geom(f"robot/{side}_ankle_roll_link_collision_13").id][
                None
            ].copy()
            self.patches[side + "_toe"] = Patch(
                side + "_toe", foot, toe, np.array([0.005])
            )
            body = m.body("robot/" + side + "_wrist_roll_link").id
            gid = m.geom("robot/" + side + "_wrist_roll_link_collision_00").id
            size = m.geom_size[gid]
            center = m.geom_pos[gid]
            points = np.array(
                [
                    center + [a * size[0], b * size[1], -size[2]]
                    for a, b in [(-1, -1), (-1, 1), (1, -1), (1, 1)]
                ]
            )
            if hand_support == "corner":
                points = np.array(
                    [
                        center
                        + [size[0], size[1] if side == "left" else -size[1], -size[2]]
                    ]
                )
            elif hand_support != "flat":
                raise ValueError("hand_support must be corner or flat")
            self.patches[side + "_hand"] = Patch(side + "_hand", body, points)
            body = m.body("robot/" + side + "_knee_link").id
            # Anterior surface of the proximal shin sphere. Refine its local
            # contact location from the quadruped seed before fixing an anchor.
            self.patches[side + "_knee"] = Patch(
                side + "_knee", body, np.array([[0.0, 0.0, -0.060]]), np.array([0.028])
            )

    def set_state(self, qpos, qvel=None, qacc=None):
        m, d = self.model, self.data
        d.qpos[:] = qpos
        d.qvel[:] = 0.0 if qvel is None else qvel
        mujoco.mj_forward(m, d)
        required = d.qfrc_bias.copy() - d.qfrc_passive
        if qacc is not None:
            mass = np.empty((m.nv, m.nv))
            mujoco.mj_fullM(m, d, mass)
            required += mass @ qacc
        return required

    def points_jacobian(self, names):
        points = []
        blocks = []
        owners = []
        m, d = self.model, self.data
        for name in names:
            patch = self.patches[name]
            R = d.xmat[patch.body].reshape(3, 3)
            for k, local in enumerate(patch.points):
                point = d.xpos[patch.body] + R @ local
                if patch.radii is not None:
                    point = point - np.array([0.0, 0.0, patch.radii[k]])
                jac = np.empty((3, m.nv))
                mujoco.mj_jac(m, d, jac, None, point, patch.body)
                points.append(point)
                blocks.append(jac.T)
                owners.append(name)
        return np.array(points), np.concatenate(blocks, axis=1), owners

    def motor_map(self, q):
        from .lie_dynamics import motor_torques

        # Batched basis vectors construct tau_motor = T @ tau_joint.
        mapped, valid = motor_torques(np.repeat(q[None], 25, axis=0), np.eye(25))
        return mapped.T, bool(valid.all())

    def geometry(self):
        gaps = ground_gaps(self.model, self.data, self.geom_ids)
        penetration = np.zeros(len(self.geom_ids))
        for c in self.data.contact:
            if any(
                self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE for g in c.geom
            ):
                continue
            for g in c.geom:
                if int(g) in self.gindex:
                    k = self.gindex[int(g)]
                    penetration[k] = max(penetration[k], -float(c.dist))
        return gaps, penetration

    def allocate(self, qpos, names, qvel=None, qacc=None, enforce_limits=True):
        required = self.set_state(qpos, qvel, qacc)
        points, J, owners = self.points_jacobian(names)
        T, valid = self.motor_map(qpos[7:])
        result = solve_forces(
            required,
            J,
            self.limits,
            motor_map=T,
            weights=self.weights,
            enforce_limits=enforce_limits,
        )
        gaps, penetration = self.geometry()
        result["force_balance_feasible"] = result["feasible"]
        # Ideal rigid-contact geometry only, never evidence of an actual rollout.
        result["geometry_feasible"] = bool(
            abs(points[:, 2]).max() < 1e-4
            and gaps.min() > -1e-4
            and penetration.max() < 1e-4
        )
        lo, hi = self.model.jnt_range[self.jids].T
        result["joint_limits_feasible"] = bool(
            np.all(qpos[7:] >= lo - 1e-8) and np.all(qpos[7:] <= hi + 1e-8)
        )
        result["feasible"] = bool(
            result["feasible"]
            and result["geometry_feasible"]
            and result["joint_limits_feasible"]
            and valid
            and np.max(abs(result["motor_torque"]) / self.limits) <= 1.001
        )
        result.update(points=points, owners=owners, linkage_valid=valid)
        return result
