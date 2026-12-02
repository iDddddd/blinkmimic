"""Measured motor-side effort and its shared real/imagined reward convention."""
import torch

from .motion import CONTROL_DT


def selected_motor_groups(controller):
    if controller is None:
        raise ValueError('Motor torque reward requires the F1 linkage controller')
    expected = {'waist': ('waist_pitch_joint', 'waist_roll_joint'),
                'left_ankle': ('left_ankle_pitch_joint',),
                'right_ankle': ('right_ankle_pitch_joint',)}
    groups = []
    for name, joints in expected.items():
        group = next((g for g in controller.groups if g.name == name), None)
        if group is None or tuple(controller.joint_names[i] for i in group.indices.tolist()) != joints:
            raise ValueError(f'Motor torque reward requires linkage group {name}: {joints}')
        if (group.effort_limits <= 0).any():
            raise ValueError('Motor torque normalization requires positive motor effort limits')
        groups.append(group)
    return groups


def applied_motor_effort(groups):
    """Mean of squared actual motor torque / motor limit (4 motors, no joint-side torque)."""
    return sum((g.motor_applied / g.effort_limits).square().sum(-1) for g in groups) / 4


def motor_effort_reward(cost, weight):
    # Curriculum: keep the device tensor live so captured training graphs read
    # the current level when they replay. The fixed-reward path stays scalar.
    if isinstance(weight, torch.Tensor) and weight.ndim == 1:
        return -CONTROL_DT * (cost * weight).sum(-1)
    return -weight * CONTROL_DT * cost


def peak_power_reward(peak_kw, cfg):
    excess = (peak_kw * (1000. / cfg.getup_peak_power_threshold_w) - 1.).relu()
    return -CONTROL_DT * cfg.getup_peak_power_weight * excess.square()


# Missing keys in older checkpoints describe the original four-motor reward.
DEFAULTS = dict(motor_torque_scope='linkage', motor_torque_weight=0.,
                waist_pitch_torque_weight=0., waist_roll_torque_weight=0., ankle_pitch_torque_weight=0.)


def motor_torque_config(args):
    return {k: args.get(k, default) for k, default in DEFAULTS.items()}


def validate_motor_torque_config(args, cfg):
    if motor_torque_config(args) != {k: getattr(cfg, k) for k in DEFAULTS}:
        raise ValueError('Checkpoint motor torque reward differs from requested configuration; start a new run')


class MotorEffortMeasurement:
    """Measure a fixed scalar cost, or raw components for reweightable replay."""
    def __init__(self, controller, cfg):
        self.groups = selected_motor_groups(controller)
        self.controller = controller
        self.legacy = cfg.motor_torque_scope == 'linkage'
        self.components = getattr(cfg, 'getup_torque_curriculum', False)
        if self.legacy:
            if self.components:
                raise ValueError('Get-up torque curriculum requires full-body motor effort')
            return
        self.direct = controller.direct_indices
        self.direct_limits = controller.effort_limits[self.direct]
        self.waist = self.groups[0].indices
        # Nominal joint-side effort scales, not physical motor limits or output clamps.
        self.waist_limits = controller.effort_limits[self.waist]
        if len(self.direct) != 21 or (self.direct_limits <= 0).any() or (self.waist_limits <= 0).any():
            raise ValueError('Full-body effort needs 21 direct motors and positive torque scales')
        if self.components:
            return
        scale = cfg.motor_effort_scale
        self.base = cfg.motor_torque_weight / scale
        self.pitch = cfg.waist_pitch_torque_weight / scale
        self.roll = cfg.waist_roll_torque_weight / scale
        self.ankle = cfg.ankle_pitch_torque_weight / scale

    def positive_power_kw(self, joint_velocity):
        # Direct axes are motor-equivalent; for transmissions use their actual motor-side feedback.
        direct = self.direct
        power = (self.controller.torque[:, direct] * joint_velocity[:, direct]).relu().sum(-1)
        power = power + sum((g.motor_applied * g.motor_velocity).relu().sum(-1) for g in self.groups)
        return power * .001

    def sample(self):
        if self.legacy:
            return applied_motor_effort(self.groups)
        waist, left, right = self.groups
        ankles = ((left.motor_applied / left.effort_limits).square() +
                  (right.motor_applied / right.effort_limits).square()).squeeze(-1)
        tau = self.controller.torque
        direct = (tau[:, self.direct] / self.direct_limits).square().sum(-1)
        waist_motors = (waist.motor_applied / waist.effort_limits).square().sum(-1)
        whole_body, ankle_pitch = (direct + waist_motors + ankles) / 25, ankles / 2
        if self.components:
            axes = (tau[:, self.waist] / self.waist_limits).square()
            return torch.stack((whole_body, axes[:, 0], axes[:, 1], ankle_pitch), -1)
        cost = self.base * whole_body + self.ankle * ankle_pitch
        if self.pitch or self.roll:
            axes = (tau[:, self.waist] / self.waist_limits).square()
            cost = cost + self.pitch * axes[:, 0] + self.roll * axes[:, 1]
        return cost


class ClosedChainMotorEffort:
    """Physical actuator measurements for the closed-chain position servos (gear 1).

    The two waist costs are *output axes*. By virtual work tau_q = (dm/dq)^T tau_m.
    The full-body term counts each motor exactly once, including ankle roll drives.
    """
    def __init__(self, cfg, motor_names, effort_limits, waist_axis_limits, device):
        if len(set(motor_names)) != 25:
            raise ValueError('Expected 25 distinct physical motor axes')
        # Preload indices: indexing with a Python list copies it to CUDA during graph capture.
        self.waist = torch.tensor([motor_names.index(s + '_waist_motor_joint') for s in ('left', 'right')], device=device)
        self.ankle = torch.tensor([motor_names.index(s + '_ankle_pitch_drive_joint') for s in ('left', 'right')], device=device)
        self.legacy_ids = torch.cat((self.waist, self.ankle))
        self.limits, self.axis_limits = (torch.as_tensor(x, device=device, dtype=torch.float32)
                                        for x in (effort_limits, waist_axis_limits))
        if self.limits.shape != (25,) or self.axis_limits.shape != (2,) or any(
                not (torch.isfinite(x) & (x > 0)).all() for x in (self.limits, self.axis_limits)):
            raise ValueError('Motor and waist axis normalization scales must be finite and positive')
        self.components = cfg.getup_torque_curriculum
        self.legacy = cfg.motor_torque_scope == 'linkage'
        self.axis_needed = self.components or bool(cfg.waist_pitch_torque_weight or cfg.waist_roll_torque_weight)
        if not self.legacy and not self.components:
            self.weights = self.limits.new_tensor([cfg.motor_torque_weight, cfg.waist_pitch_torque_weight,
                                                   cfg.waist_roll_torque_weight, cfg.ankle_pitch_torque_weight])
            self.weights = self.weights / cfg.motor_effort_scale if cfg.motor_effort_scale else self.weights

    @staticmethod
    def positive_power_kw(tau, motor_velocity):
        return (tau * motor_velocity).clamp_min(0).sum(-1) * .001

    def sample(self, tau, waist_dmotor_dq=None):
        normalized = (tau / self.limits).square()
        if self.legacy:
            return normalized[:, self.legacy_ids].mean(-1)
        body, ankle = normalized.mean(-1), normalized[:, self.ankle].mean(-1)
        if self.axis_needed:
            if waist_dmotor_dq is None:
                raise ValueError('Waist axis costs require the measured-pose motor Jacobian')
            axes = ((waist_dmotor_dq * tau[:, self.waist, None]).sum(1) / self.axis_limits).square()
        else:
            axes = tau.new_zeros((len(tau), 2))
        values = torch.cat((body[:, None], axes, ankle[:, None]), -1)
        return values if self.components else (values * self.weights).sum(-1)
