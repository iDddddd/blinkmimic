"""Analytic MDP heads shared by the simulator and the world model (SuperMimic paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity of the root link frame, joint positions and velocities. ``J`` is the number of joints.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .kinematics import Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, yaw_mat
from .sensing import SensingCfg, obs_noise
from .in_place import InPlaceCfg, InPlaceReward


def state_dim(J: int) -> int:
    return 3 + 4 + 3 + 3 + J + J


def obs_dim(J: int) -> int:
    return J + J + 3 + 3 + J + 6


def obs_scale(J: int) -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    return torch.cat(
        (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(J), torch.ones(6))
    )


CONTACT_Z = 0.045  # ankle-roll link origin height below which a foot counts as in contact (as in tools/eval_metrics.py)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    motor_torque_weight: float = 0.0
    ankle_chair_weight: float = 0.0
    seat_slide_weight: float = 0.0
    foot_landing_weight: float = 0.0
    foot_landing_speed_std: float = 0.5
    foot_landing_force_threshold: float = 1.0
    in_place: InPlaceCfg = InPlaceCfg()

    motor_torque_scope: str = 'linkage'
    waist_pitch_torque_weight: float = 0.
    waist_roll_torque_weight: float = 0.
    ankle_pitch_torque_weight: float = 0.
    getup_torque_curriculum: bool = False
    getup_legacy_posture: bool = False  # historical evaluation only
    getup_peak_power_threshold_w: float = 1000.
    getup_peak_power_weight: float = 1.

    @property
    def motor_effort_scale(self):
        return (self.motor_torque_weight + self.waist_pitch_torque_weight +
                self.waist_roll_torque_weight + self.ankle_pitch_torque_weight)

    def __post_init__(self):
        for name in ('foot_landing_weight', 'foot_landing_force_threshold', 'motor_torque_weight',
                     'waist_pitch_torque_weight', 'waist_roll_torque_weight', 'ankle_pitch_torque_weight'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not math.isfinite(self.getup_peak_power_weight) or self.getup_peak_power_weight < 0:
            raise ValueError('getup_peak_power_weight must be finite and nonnegative')
        if not math.isfinite(self.getup_peak_power_threshold_w) or self.getup_peak_power_threshold_w <= 0:
            raise ValueError('getup_peak_power_threshold_w must be finite and positive')
        if not math.isfinite(self.foot_landing_speed_std) or self.foot_landing_speed_std <= 0:
            raise ValueError('foot_landing_speed_std must be finite and positive')
        if self.getup_torque_curriculum and (self.motor_torque_scope != 'full_body' or self.motor_torque_weight != .1):
            raise ValueError('Get-up curriculum requires full_body and an initial motor_torque_weight of 0.1')
        if self.motor_torque_scope not in ('linkage', 'full_body'):
            raise ValueError('motor_torque_scope must be linkage or full_body')
        if self.motor_torque_scope == 'linkage' and any((self.waist_pitch_torque_weight,
                self.waist_roll_torque_weight, self.ankle_pitch_torque_weight)):
            raise ValueError('Separate waist/ankle weights require --motor_torque_scope full_body')
        if not math.isfinite(self.motor_effort_scale):
            raise ValueError('Total motor torque weight must be finite')
        if not math.isfinite(self.ankle_chair_weight) or self.ankle_chair_weight < 0:
            raise ValueError('ankle_chair_weight must be finite and nonnegative')
        if not math.isfinite(self.seat_slide_weight) or self.seat_slide_weight < 0:
            raise ValueError('seat_slide_weight must be finite and nonnegative')


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J



class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg(), chair_slice=None):  # fmt: skip
        self.forward_task = None
        if getattr(kin, 'tracking_profile', None) in ('forward_nominal_v1', 'forward_randomized_v1', 'forward_randomized_linkage_v1'):
            from .forward_tracking import ForwardTracking
            self.forward_task = ForwardTracking(kin, motion)
            cfg = self.forward_task.config(cfg)
        self.max_step_reward = .14 if self.forward_task is not None else MAX_STEP_REWARD
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.getup = None
        if cfg.getup_torque_curriculum:
            from .getup_phase import GetupPhase
            self.getup = GetupPhase(motion, kin.tracked_bodies, cfg)
        self.in_place = InPlaceReward(motion, cfg.in_place, kin) if cfg.in_place.motions else None
        self.chair_slice = chair_slice
        self.contact_z = kin.contact_z
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.obs_dim, self.xi_dim = obs_dim(J), xi_dim
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        self.obs_noise = obs_noise(sensing, J).to(dev)
        self.obs_scale = obs_scale(J).to(dev)
        # InstantTrack contact reward (training only): tracked-body indices of the feet, set by the trainer
        self.feet: list[int] | torch.Tensor = []

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(mm3(Rt, self.motion.root_R[f]))
        return torch.cat((q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, rel), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0, previous_S=None):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        ``w_contact`` > 0 adds the InstantTrack contact term: a smooth foot-contact indicator (using the
        robot's foot-origin height threshold) matched to the reference's contact state, plus low horizontal foot speed while
        the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward."""
        if self.forward_task is not None:
            return self.forward_task.reward(self, S, f, a, a_prev, terms, previous_S)
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.body_p[f] - rp.unsqueeze(-2))
        ref_bR = mm3(dR.unsqueeze(-3), m.body_R[f])
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((m.body_v[f] - bv) ** 2).sum(-1).mean(-1)
        e_av = ((m.body_w[f] - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (
            torch.exp(-e_pos / c.body_pos_std**2)
            + torch.exp(-e_ori / c.body_ori_std**2)
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        if self.getup is not None:
            if self.getup.legacy:
                release = .8 * self.getup.freedom[f]
                posture = self.getup.posture(p[..., 2], bR[..., self.getup.torso, 2, 2], f)
                r_track = torch.lerp(r_track, 5. * posture, release)
            else:
                release = (1 - self.getup.tracking) * self.getup.freedom[f]
                r_track = r_track * (1 - release)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        deadline_terms = {}
        if self.getup is not None and not self.getup.legacy:
            deadline = self.getup.deadline_score(p[..., 2], f)
            r = r + deadline
            deadline_terms = {'getup_deadline': deadline}
        in_place_terms = self.in_place(S, f, bp) if self.in_place is not None else {}
        if self.in_place is not None:
            r = r + in_place_terms['in_place_penalty'] + in_place_terms['in_place_foot_spacing_reward']
        if w_contact > 0:
            fz, rz = bp[..., self.feet, 2], m.body_p[f][..., self.feet, 2]
            c_sim = torch.sigmoid((self.contact_z - fz) / 0.005)
            rc = getattr(m, "ref_contact", None)  # MotionLib.set_ref_contact (--ref_contact_fix), else the robot threshold
            c_ref = rc[f] if rc is not None else (rz < self.contact_z).float()
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            contact = r_contact.mean(-1)
            if self.getup is not None:
                contact = contact * (1 - release)
            r = r + w_contact * contact * CONTROL_DT
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
                **deadline_terms, **in_place_terms,
            }
        return r

    def _relative_fall_errors(self, S, f):
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        if self.getup is not None:
            # Equivalent to continuously widening the reference bands to infinity.
            strict = 1 - self.getup.freedom[f]
            e_z, e_tilt = strict * e_z, strict * e_tilt
        return e_z, e_tilt

    def termination(self, S, f, previous_S=None) -> torch.Tensor:
        if self.forward_task is not None:
            return self.forward_task.termination(S, f, previous_S)
        e_z, e_tilt = self._relative_fall_errors(S, f)
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04, previous_S=None) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        if self.forward_task is not None:
            return self.forward_task.soft_termination(S, f, tz, tt, previous_S)
        e_z, e_tilt = self._relative_fall_errors(S, f)
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        if self.getup is not None:
            # Suppress even the sigmoid floor when the reference constraint is disabled.
            return torch.where(self.getup.freedom[f] == 1, 0., 1 - alive)
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        from .chairs import relative_chair_context
        xi = relative_chair_context(S, xi, self.chair_slice)
        m = self.motion
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.body_p[f] - rp.unsqueeze(-2))
        e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi), -1)
