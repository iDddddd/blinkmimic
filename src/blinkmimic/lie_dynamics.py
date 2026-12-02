"""Contact-aware diagnostics for F1 floor-rise reference trajectories.

Inverse joint torques are only meaningful together with the unactuated base
wrench. This module always retains it. No fictitious root actuator is applied.
"""

from __future__ import annotations

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation, Slerp

FOCUS = np.array([3, 4, 9, 10, 12, 13])


def ground_gaps(model, data, ids):
    """Lowest surface height above the horizontal z=0 evaluation floor."""
    kinds = model.geom_type[ids]
    sizes = model.geom_size[ids]
    zaxis = data.geom_xmat[ids].reshape(-1, 3, 3)[:, 2]
    extent = sizes[:, 0].copy()
    cylinder = kinds == mujoco.mjtGeom.mjGEOM_CYLINDER
    extent[cylinder] = sizes[cylinder, 1] * abs(zaxis[cylinder, 2]) + sizes[
        cylinder, 0
    ] * np.sqrt(np.maximum(0.0, 1 - zaxis[cylinder, 2] ** 2))
    capsule = kinds == mujoco.mjtGeom.mjGEOM_CAPSULE
    extent[capsule] += sizes[capsule, 1] * abs(zaxis[capsule, 2])
    box = kinds == mujoco.mjtGeom.mjGEOM_BOX
    extent[box] = np.sum(abs(zaxis[box]) * sizes[box], axis=1)
    supported = np.isin(
        kinds,
        [
            mujoco.mjtGeom.mjGEOM_SPHERE,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            mujoco.mjtGeom.mjGEOM_BOX,
        ],
    )
    if not supported.all():
        raise ValueError("Unsupported collision primitive for analytic ground gap")
    return data.geom_xpos[ids, 2] - extent


def differentiate(model, qpos, dt):
    if not np.isfinite(dt) or dt <= 0 or len(qpos) < 3:
        raise ValueError("Need at least three frames and positive finite dt")
    v = np.empty((len(qpos), model.nv))
    a = np.empty_like(v)
    before = np.empty(model.nv)
    after = np.empty(model.nv)
    second = np.empty(model.nv)
    third = np.empty(model.nv)
    for i in range(len(qpos)):
        if 0 < i < len(qpos) - 1:
            # Both rotation increments are expressed in the CURRENT local frame.
            mujoco.mj_differentiatePos(model, before, 1.0, qpos[i], qpos[i - 1])
            mujoco.mj_differentiatePos(model, after, 1.0, qpos[i], qpos[i + 1])
            v[i] = (after - before) / (2 * dt)
            a[i] = (after + before) / dt**2
        else:
            direction = 1 if i == 0 else -1
            mujoco.mj_differentiatePos(model, after, 1.0, qpos[i], qpos[i + direction])
            mujoco.mj_differentiatePos(
                model, second, 1.0, qpos[i], qpos[i + 2 * direction]
            )
            v[i] = direction * (4 * after - second) / (2 * dt)
            if len(qpos) >= 4:
                mujoco.mj_differentiatePos(
                    model, third, 1.0, qpos[i], qpos[i + 3 * direction]
                )
                a[i] = (-5 * after + 4 * second - third) / dt**2
            else:
                a[i] = (second - 2 * after) / dt**2
    return v, a


def inverse_forces(model, qpos, qvel, qacc):
    data = mujoco.MjData(model)
    out = np.empty_like(qvel)
    for i in range(len(qpos)):
        data.qpos[:] = qpos[i]
        data.qvel[:] = qvel[i]
        data.qacc[:] = qacc[i]
        mujoco.mj_inverse(model, data)
        out[i] = data.qfrc_inverse
    return out


def effort_metrics(tau, dt):
    duration = (len(tau) - 1) * dt
    integral = np.trapezoid(np.asarray(tau) ** 2, dx=dt, axis=0)
    return dict(
        rms_Nm=np.sqrt(integral / duration).tolist(),
        peak_Nm=np.max(np.abs(tau), axis=0).tolist(),
        integral_squared_Nm2s=integral.tolist(),
        fullbody_rms_Nm=float(np.sqrt(np.mean(integral) / duration)),
    )


def motor_torques(q, joint_tau):
    import torch
    from .f1_linkage.core import waist_inverse, ankle_inverse

    q = torch.as_tensor(q, dtype=torch.float64)
    tau = np.asarray(joint_tau).copy()
    valid = np.ones(len(q), dtype=bool)
    for ids, result in [
        (
            [12, 13],
            waist_inverse(q[:, 12:14], torch.zeros_like(q[:, 12:14]), feedback=True),
        ),
        ([4], ankle_inverse(q[:, [4]])),
        ([10], ankle_inverse(q[:, [10]])),
    ]:
        tau[:, ids] = np.einsum("nji,nj->ni", result.J.numpy(), tau[:, ids])
        valid &= result.valid.numpy()
    return tau, valid


def motor_velocities(q, qd):
    import torch
    from .f1_linkage.core import waist_inverse, ankle_inverse

    q = torch.as_tensor(q, dtype=torch.float64)
    speed = np.asarray(qd).copy()
    for ids, result in [
        (
            [12, 13],
            waist_inverse(q[:, 12:14], torch.zeros_like(q[:, 12:14]), feedback=True),
        ),
        ([4], ankle_inverse(q[:, [4]])),
        ([10], ankle_inverse(q[:, [10]])),
    ]:
        jac = result.J.numpy().copy()
        valid = result.valid.numpy()
        jac[~valid] = np.eye(len(ids))
        speed[:, ids] = np.linalg.solve(jac, speed[:, ids, None])[..., 0]
        speed[np.ix_(~valid, ids)] = (
            1e3  # Finite rejected-candidate penalty, never a valid velocity.
        )
    return speed


def limit_actuation(q, qd, requested_joint_torque, limits, speed_limits):
    """Map generalized torque to hardware motors, limit, and map back."""
    import torch
    from .f1_linkage.core import waist_inverse, ankle_inverse

    qt = torch.as_tensor(q[None], dtype=torch.float64)
    J = np.eye(25)
    for ids, result in [
        (
            [12, 13],
            waist_inverse(qt[:, 12:14], torch.zeros_like(qt[:, 12:14]), feedback=True),
        ),
        ([4], ankle_inverse(qt[:, [4]])),
        ([10], ankle_inverse(qt[:, [10]])),
    ]:
        if not bool(result.valid.all()):
            raise ValueError("Linkage pose outside valid feedback geometry")
        J[np.ix_(ids, ids)] = result.J.numpy()[0]
    motor = np.clip(J.T @ requested_joint_torque, -limits, limits)
    velocity = np.linalg.solve(J, qd)
    motor[(abs(velocity) > speed_limits) & (motor * velocity > 0)] = 0.0
    return np.linalg.solve(J.T, motor), motor


def forward_check(robot, arrays, dt, hold_seconds=2.0):
    """Independent torque-limited feedforward + joint-PD diagnostic.

    This is explicitly NOT the learned BlinkMimic policy nor the production
    motor-PD controller. Failure is reported as failure of this tracker.
    """
    from .f1.f1_constants import JOINT_ACTUATOR_PARAMS
    from .native_assets import configure_explicit_actuators

    m = robot.model
    d = mujoco.MjData(m)
    aids = np.array([m.actuator("robot/" + n).id for n in robot.robot.joint_names])
    configure_explicit_actuators(m, aids, robot.jids, robot.robot.actuation)
    mujoco.mj_setConst(m, d)
    q = arrays["qpos"]
    v = arrays["qvel"]
    ff = arrays["joint_torque"]
    d.qpos[:] = q[0]
    d.qvel[:] = v[0]
    mujoco.mj_forward(m, d)
    kp = np.array([JOINT_ACTUATOR_PARAMS[n].kp for n in robot.robot.joint_names])
    kd = np.array([JOINT_ACTUATOR_PARAMS[n].kd for n in robot.robot.joint_names])
    duration = (len(q) - 1) * dt
    physics_dt = float(m.opt.timestep)
    actual_q = []
    actual_motor = []
    actual_joint = []
    times = []
    root_error = []
    joint_error = []
    orientation_error = []
    actual_motor_speed = []
    ground_penetration = []
    self_penetration = []
    joint_limit_excess = []
    lo, hi = m.jnt_range[robot.jids].T
    hold_ff = inverse_forces(m, q[-1:], np.zeros((1, m.nv)), np.zeros((1, m.nv)))[0, 6:]
    failure = None
    for k in range(round((duration + hold_seconds) / physics_dt) + 1):
        t = k * physics_dt
        f = min(t / dt, len(q) - 1)
        i = min(int(f), len(q) - 2)
        mix = f - i
        target = (1 - mix) * q[i] + mix * q[i + 1]
        target_v = (1 - mix) * v[i] + mix * v[i + 1] if t < duration else np.zeros(m.nv)
        feedforward = (1 - mix) * ff[i] + mix * ff[i + 1] if t < duration else hold_ff
        requested = (
            feedforward
            + kp * (target[7:] - d.qpos[7:])
            + kd * (target_v[6:] - d.qvel[6:])
        )
        try:
            torque, motor = limit_actuation(
                d.qpos[7:], d.qvel[6:], requested, robot.limits, robot.speed_limits
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            failure = str(exc)
            break
        d.ctrl[aids] = torque
        mujoco.mj_forward(m, d)
        penetration = [0.0, 0.0]
        for c in d.contact:
            ground = any(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE for g in c.geom)
            category = 0 if ground else 1
            penetration[category] = max(penetration[category], -float(c.dist))
        ground_penetration.append(penetration[0])
        self_penetration.append(penetration[1])
        joint_limit_excess.append(
            float(np.maximum(np.maximum(lo - d.qpos[7:], d.qpos[7:] - hi), 0).max())
        )
        actual_motor_speed.append(
            motor_velocities(d.qpos[None, 7:], d.qvel[None, 6:])[0]
        )
        rotation_error = np.empty(3)
        target_quat = target[3:7] / np.linalg.norm(target[3:7])
        mujoco.mju_subQuat(rotation_error, d.qpos[3:7], target_quat)
        orientation_error.append(float(np.linalg.norm(rotation_error)))
        actual_q.append(d.qpos.copy())
        actual_motor.append(motor)
        actual_joint.append(torque)
        times.append(t)
        root_error.append(np.linalg.norm(d.qpos[:3] - target[:3]))
        joint_error.append(np.sqrt(np.mean((d.qpos[7:] - target[7:]) ** 2)))
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or np.max(abs(d.qvel)) > 200:
            failure = "nonfinite or divergent state"
            break
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, d.qpos[3:7])
    complete = (
        failure is None
        and bool(times)
        and times[-1] >= duration + hold_seconds - physics_dt
    )
    success = bool(
        complete
        and d.qpos[2] > 0.8
        and R[8] > 0.9
        and max(root_error) < 0.2
        and max(joint_error) < 0.3
        and max(orientation_error) < 0.5
        and max(ground_penetration) < 0.005
        and max(self_penetration) < 0.003
        and max(joint_limit_excess) < 0.02
        and np.max(abs(np.asarray(actual_motor_speed)) / robot.speed_limits) <= 1.0
        and np.linalg.norm(d.qvel[:6]) < 0.5
    )
    summary = dict(
        controller="torque_limited_inverse_feedforward_plus_joint_PD; not learned policy",
        success=success,
        error=failure,
        completed=complete,
        simulated_seconds=float(times[-1]) if times else 0.0,
        final_root_z_m=float(d.qpos[2]),
        final_up=float(R[8]),
        root_error_peak_m=float(max(root_error)) if root_error else None,
        joint_error_peak_rad=float(max(joint_error)) if joint_error else None,
        root_orientation_error_peak_rad=max(orientation_error, default=None),
        actual_ground_penetration_max_m=max(ground_penetration, default=None),
        actual_self_penetration_max_m=max(self_penetration, default=None),
        actual_joint_limit_excess_rad=max(joint_limit_excess, default=None),
        actual_motor_speed_ratio_peak=float(
            np.max(abs(np.asarray(actual_motor_speed)) / robot.speed_limits)
        )
        if actual_motor_speed
        else None,
        final_base_speed=float(np.linalg.norm(d.qvel[:6])),
        no_root_actuation=True,
        hold_seconds=hold_seconds,
    )
    history = dict(
        time=np.array(times),
        qpos=np.array(actual_q),
        motor_torque=np.array(actual_motor),
        joint_torque=np.array(actual_joint),
        root_error=np.array(root_error),
        joint_error=np.array(joint_error),
        root_orientation_error=np.array(orientation_error),
        motor_velocity=np.array(actual_motor_speed),
        ground_penetration=np.array(ground_penetration),
        self_penetration=np.array(self_penetration),
        joint_limit_excess=np.array(joint_limit_excess),
        physics_dt=physics_dt,
    )
    return summary, history


def sample_motion(path, start, end, hz, scale=1.0):
    from .f1.f1_constants import JOINT_NAMES

    with np.load(path, allow_pickle=False) as f:
        original_t = np.arange(len(f["root_pos"])) / float(f["fps"])
        # Exact endpoint, with the actual uniform timestep returned explicitly.
        frames = round((end - start) * scale * hz) + 1
        source_t = np.linspace(start, end, frames)
        if start < 0 or end > original_t[-1] or end <= start:
            raise ValueError("Requested interval is outside source motion")
        names = f["joint_names"].tolist()
        joints = f["joint_pos"][:, [names.index(n) for n in JOINT_NAMES]]
        linear = lambda a: np.column_stack(
            [np.interp(source_t, original_t, a[:, j]) for j in range(a.shape[1])]
        )
        quat = Slerp(original_t, Rotation.from_quat(f["root_quat"][:, [1, 2, 3, 0]]))(
            source_t
        ).as_quat()[:, [3, 0, 1, 2]]
        qpos = np.column_stack([linear(f["root_pos"]), quat, linear(joints)])
    return qpos, (end - start) * scale / (frames - 1), source_t


def coordinates(qpos, anchor):
    r = Rotation.from_quat(qpos[:, [4, 5, 6, 3]])
    rv = (anchor.inv() * r).as_rotvec()
    # Principal rotation logs jump at pi during the supine-to-prone roll.
    # Choose equivalent 2*pi branches continuously before fitting/smoothing.
    for i in range(1, len(rv)):
        angle = np.linalg.norm(rv[i])
        if angle > 1e-10:
            candidates = rv[i] + np.arange(-2, 3)[:, None] * (2 * np.pi) * rv[i] / angle
            rv[i] = candidates[
                np.argmin(np.linalg.norm(candidates - rv[i - 1], axis=1))
            ]
    return np.column_stack([qpos[:, :3], rv, qpos[:, 7:]])


def positions(x, anchor):
    quat = (anchor * Rotation.from_rotvec(x[:, 3:6])).as_quat()[:, [3, 0, 1, 2]]
    return np.column_stack([x[:, :3], quat, x[:, 6:]])


class LieModel:
    def __init__(self):
        from .robot import get_robot
        from .native_assets import build_model
        from .f1.f1_constants import JOINT_ACTUATOR_PARAMS

        self.robot = get_robot("f1_25dof_linkage")
        self.model = build_model(self.robot)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.jids = np.array([m.joint("robot/" + n).id for n in self.robot.joint_names])
        self.qa = m.jnt_qposadr[self.jids]
        self.va = m.jnt_dofadr[self.jids]
        if not np.array_equal(self.qa, np.arange(7, 32)):
            raise ValueError("Unexpected F1 qpos order")
        self.limits = np.array(
            [JOINT_ACTUATOR_PARAMS[n].effort_limit for n in self.robot.joint_names]
        )
        self.limits[12:14] = 15.0
        self.speed_limits = np.array(
            [JOINT_ACTUATOR_PARAMS[n].velocity_limit for n in self.robot.joint_names]
        )
        self.speed_limits[12:14] = 9.42
        self.geom_ids = np.flatnonzero(
            (m.geom_contype != 0) & (m.geom_type != mujoco.mjtGeom.mjGEOM_PLANE)
        )
        self.gindex = {int(g): i for i, g in enumerate(self.geom_ids)}
        self.mass = float(m.body_mass.sum())
        self.bw = self.mass * abs(m.opt.gravity[2])
        self.weights = np.ones(25)
        self.weights[FOCUS] = 4.0

    def evaluate(self, qpos, dt):
        m, d = self.model, self.data
        v, a = differentiate(m, qpos, dt)
        n, ng = len(qpos), len(self.geom_ids)
        tau = np.empty((n, m.nv))
        penetration = np.zeros((n, ng, 2))
        slip = np.zeros((n, ng))
        loads = np.zeros((n, ng))
        gaps = np.empty((n, ng))
        force = np.empty(6)
        jp = np.empty((3, m.nv))
        for i in range(n):
            d.qpos[:] = qpos[i]
            d.qvel[:] = v[i]
            d.qacc[:] = a[i]
            mujoco.mj_inverse(m, d)
            tau[i] = d.qfrc_inverse
            gaps[i] = ground_gaps(m, d, self.geom_ids)
            for k in range(d.ncon):
                c = d.contact[k]
                g0, g1 = map(int, c.geom)
                ground = (
                    m.geom_type[g0] == mujoco.mjtGeom.mjGEOM_PLANE
                    or m.geom_type[g1] == mujoco.mjtGeom.mjGEOM_PLANE
                )
                for gid in (g0, g1):
                    if gid not in self.gindex:
                        continue
                    j = self.gindex[gid]
                    penetration[i, j, 0 if ground else 1] = max(
                        penetration[i, j, 0 if ground else 1], -c.dist
                    )
                    if ground:
                        mujoco.mj_contactForce(m, d, k, force)
                        load = max(0.0, float(force[0]))
                        loads[i, j] += load
                        mujoco.mj_jac(m, d, jp, None, c.pos, int(m.geom_bodyid[gid]))
                        speed = np.linalg.norm((jp @ v[i])[:2])
                        slip[i, j] = max(slip[i, j], speed * min(1.0, load / 20.0))
        motor, valid = motor_torques(qpos[:, 7:], tau[:, 6:])
        return dict(
            qpos=qpos,
            qvel=v,
            qacc=a,
            inverse=tau,
            joint_torque=tau[:, 6:],
            motor_torque=motor,
            linkage_valid=valid,
            penetration=penetration,
            loaded_slip=slip,
            contact_load=loads,
            ground_gap=gaps,
            motor_velocity=motor_velocities(qpos[:, 7:], v[:, 6:]),
        )

    def summary(self, arrays, dt):
        f = arrays["inverse"]
        mt = arrays["motor_torque"]
        q = arrays["qpos"][:, 7:]
        lo, hi = self.model.jnt_range[self.jids].T
        root_force = np.linalg.norm(f[:, :3], axis=1)
        root_moment = np.linalg.norm(f[:, 3:6], axis=1)
        metrics = dict(
            duration_s=(len(q) - 1) * dt,
            joint=effort_metrics(arrays["joint_torque"], dt),
            motor=effort_metrics(mt, dt),
            root_force_rms_N=float(np.sqrt(np.mean(root_force**2))),
            root_force_peak_N=float(root_force.max()),
            root_moment_peak_Nm=float(root_moment.max()),
            ground_penetration_max_m=float(arrays["penetration"][:, :, 0].max()),
            self_penetration_max_m=float(arrays["penetration"][:, :, 1].max()),
            loaded_slip_peak_m_s=float(arrays["loaded_slip"].max()),
            motor_limit_ratio_peak=float(np.max(abs(mt) / self.limits)),
            motor_speed_ratio_peak=float(
                np.max(abs(arrays["motor_velocity"]) / self.speed_limits)
            ),
            joint_limit_excess_rad=float(
                np.maximum(np.maximum(lo - q, q - hi), 0).max()
            ),
            linkage_invalid_frames=int((~arrays["linkage_valid"]).sum()),
            acceleration_rms=float(np.sqrt(np.mean(arrays["qacc"][:, 6:] ** 2))),
            jerk_rms=float(
                np.sqrt(np.mean(np.gradient(arrays["qacc"][:, 6:], dt, axis=0) ** 2))
            ),
        )
        metrics["inverse_feasible"] = bool(
            metrics["root_force_peak_N"] < 0.05 * self.bw
            and metrics["root_moment_peak_Nm"] < 2.0
            and metrics["motor_limit_ratio_peak"] <= 1.02
            and metrics["ground_penetration_max_m"] < 0.005
            and metrics["self_penetration_max_m"] < 0.003
            and metrics["joint_limit_excess_rad"] < 1e-5
            and metrics["linkage_invalid_frames"] == 0
            and metrics["motor_speed_ratio_peak"] <= 1.0
            and metrics["loaded_slip_peak_m_s"] < 0.1
        )
        return metrics
