"""Physics-rate explicit PD for direct joints and the F1 transmissions.

All persistent tensors are updated in place. CUDA paths have no host scalar
reads, dynamic row selection, or feedback projection. The caller must
check ``fault`` after the final physical substep as well as applying compute.
"""

from __future__ import annotations

import math
import torch

from .delay import CommandDelay

from .core import (
    _choose,
    _inverse_gain,
    _mv,
    _output,
    _safe,
    _THETA0,
    ankle_forward,
    ankle_inverse,
    matrix_inverse,
    waist_inverse,
    waist_project,
)


class _Group:
    def __init__(self, config, names, num_envs, device, dtype, ankle_limits):
        self.name = config["name"]
        self.kind = config["kind"]
        if self.kind not in ("waist", "ankle"):
            raise ValueError(f"Unknown linkage kind: {self.kind}")
        self.indices = torch.tensor(
            [names.index(name) for name in config["joint_names"]],
            device=device,
            dtype=torch.long,
        )
        width = 2 if self.kind == "waist" else 1
        if len(self.indices) != width:
            raise ValueError(f"{self.name}: expected {width} joints")
        for key in ("kp", "kd", "effort_limits", "velocity_limits"):
            values = config[key]
            if len(values) != width or any(
                not math.isfinite(v) or v < 0 for v in values
            ):
                raise ValueError(f"{self.name}: invalid {key}")
            setattr(self, key, torch.tensor(values, device=device, dtype=dtype))
        self.reference = torch.zeros(num_envs, width, device=device, dtype=dtype)
        self.fault = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.motor_velocity = torch.zeros_like(self.reference)
        self.motor_computed = torch.zeros_like(self.reference)
        self.motor_applied = torch.zeros_like(self.reference)
        self.projected = torch.zeros_like(self.fault)
        self.saturated = torch.zeros_like(self.reference, dtype=torch.bool)
        self.overspeed = torch.zeros_like(self.saturated)
        self.inverse_gain = torch.zeros(num_envs, device=device, dtype=dtype)
        self.phi0 = None
        if self.kind == "waist":
            waist_inverse(self.reference, self.reference, feedback=True)
            waist_inverse(self.reference, self.reference, feedback=False)
        if self.kind == "ankle":
            constant = torch.full((1,), _THETA0, device=device, dtype=dtype)
            self.phi0 = _output(constant)[0]
            self.lower = ankle_forward(
                torch.full_like(constant, math.radians(-24)), _phi0=self.phi0
            ).q.clamp(min=ankle_limits[0])
            self.upper = ankle_forward(
                torch.full_like(constant, math.radians(39)), _phi0=self.phi0
            ).q.clamp(max=ankle_limits[1])

    def inverse(self, q):
        if self.kind == "waist":
            return waist_inverse(q, self.reference, feedback=True)
        return ankle_inverse(q, _phi0=self.phi0)

    def project(self, target, current, reference=None):
        if self.kind == "waist":
            return waist_project(
                target, current, self.reference if reference is None else reference
            )
        bounded = _safe(target).clamp(self.lower, self.upper)
        result = ankle_inverse(bounded, _phi0=self.phi0)
        return result._replace(
            valid=result.valid & torch.isfinite(target).all(-1),
            projected=(bounded != target).any(-1),
        )


class LinkageController:
    """One reusable controller; optional command delay, always current feedback.

    ``J = dq/dmotor``. Velocities use ``inv(J)`` and motor efforts use
    ``inv(J).T``. Effort and propulsion speed limits apply only to motors;
    linked joint torques are deliberately not clamped a second time.
    """

    def __init__(self, config, num_envs, device, dtype=torch.float32, *, randomize_delay=False):
        self.config = config
        names = config.get("joint_names", config.get("joint_names25"))
        if names is None or len(names) != 25 or len(set(names)) != 25:
            raise ValueError("Linkage controller requires 25 unique joint_names")
        self.joint_names = tuple(names)
        self.delay = CommandDelay(config, num_envs, device, dtype, randomize=randomize_delay)
        # Older snapshots contain max_transmission_gain.  It is retained as a
        # compatibility field but is deliberately not enforced: deployment
        # follows the native solver, whose validity test is geometric/Jacobian
        # solvability rather than an arbitrary inverse-gain cutoff.
        self.max_transmission_gain = float(config.get("max_transmission_gain", float("inf")))
        for key in ("kp", "kd", "effort_limits"):
            values = config.get(key, config.get(key + "25"))
            if (
                values is None
                or len(values) != 25
                or any(not math.isfinite(v) or v < 0 for v in values)
            ):
                raise ValueError(f"Invalid 25-joint {key}")
            setattr(self, key, torch.tensor(values, device=device, dtype=dtype))
        self.groups = [
            _Group(g, names, num_envs, device, dtype, config["ankle_joint_limits"])
            for g in config["groups"]
        ]
        linked = [
            names.index(name)
            for group in config["groups"]
            for name in group["joint_names"]
        ]
        if len(set(linked)) != len(linked):
            raise ValueError("Linkage joint groups must not overlap")
        self.direct_indices = torch.tensor(
            [i for i in range(25) if i not in linked], device=device, dtype=torch.long
        )
        self.fault = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self._direct_fault = torch.zeros_like(self.fault)
        self.torque = torch.zeros(num_envs, 25, device=device, dtype=dtype)
        self._all_mask = torch.ones_like(self.fault)
        # Interval statistics are independent from episode resets. Saturation
        # and overspeed count the four physical linkage motors equally.
        # Fault rate samples every feedback observation, including the final
        # physics sample. Logging/reset cannot erase a newly detected fault.
        self._stats = torch.zeros(8, device=device, dtype=dtype)

    def _feedback(self, group, q, qd):
        actual = group.inverse(q)
        inv = matrix_inverse(actual.J)
        gain = _inverse_gain(inv)
        bad = (
            ~actual.valid
            | ~torch.isfinite(qd).all(-1)
            | ~torch.isfinite(inv).all(dim=(-2, -1))
        )
        group.fault.logical_or_(bad)
        group.inverse_gain.copy_(gain)
        group.reference.copy_(
            torch.where(
                (actual.valid & ~group.fault)[:, None], actual.motor, group.reference
            )
        )
        self.fault.logical_or_(group.fault)
        self._stats[6].copy_(
            torch.maximum(self._stats[6], torch.where(actual.valid, gain, 0.0).amax())
        )
        return actual, inv

    def compute(self, target, q, qd):
        """Recompute motor PD from this substep's real feedback."""
        target = self.delay.apply(target)
        direct = self.direct_indices
        direct_good = (
            torch.isfinite(target[:, direct]).all(-1)
            & torch.isfinite(q[:, direct]).all(-1)
            & torch.isfinite(qd[:, direct]).all(-1)
        )
        self._direct_fault.logical_or_(~direct_good)
        self.fault.logical_or_(self._direct_fault)
        pd = self.kp * (_safe(target) - _safe(q)) - self.kd * _safe(qd)
        self.torque.copy_(pd.clamp(-self.effort_limits, self.effort_limits))
        self.torque[:, direct] = torch.where(
            self._direct_fault[:, None], 0.0, self.torque[:, direct]
        )
        for group in self.groups:
            indices = group.indices
            actual, inv = self._feedback(group, q[:, indices], qd[:, indices])
            desired = group.project(target[:, indices], q[:, indices])
            velocity = _mv(inv, _safe(qd[:, indices]))
            computed = group.kp * (desired.motor - actual.motor) - group.kd * velocity
            group.fault.logical_or_(~desired.valid | ~torch.isfinite(computed).all(-1))
            self.fault.logical_or_(group.fault)
            clipped = computed.clamp(-group.effort_limits, group.effort_limits)
            saturated = clipped != computed
            overspeed = velocity.abs() > group.velocity_limits
            applied = torch.where(overspeed & (clipped * velocity > 0), 0.0, clipped)
            applied = torch.where(group.fault[:, None], 0.0, _safe(applied))
            self.torque[:, indices] = _safe(_mv(inv.transpose(-1, -2), applied))
            group.motor_velocity.copy_(velocity)
            group.motor_computed.copy_(computed)
            group.motor_applied.copy_(applied)
            group.projected.copy_(desired.projected)
            group.saturated.copy_(saturated)
            group.overspeed.copy_(overspeed)
            self._stats[0].add_(desired.projected.sum())
            self._stats[2].add_(saturated.sum())
            self._stats[3].add_(overspeed.sum())
            self._stats[4].add_(len(q))
            self._stats[5].add_(len(q) * len(indices))
        self._stats[1].add_(self.fault.sum())
        self._stats[7].add_(len(q))
        return self.torque

    def check_feedback(self, q, qd):
        """Latch invalid final-substep feedback without projecting it."""
        direct = self.direct_indices
        self._direct_fault.logical_or_(
            ~torch.isfinite(q[:, direct]).all(-1)
            | ~torch.isfinite(qd[:, direct]).all(-1)
        )
        self.fault.logical_or_(self._direct_fault)
        for group in self.groups:
            self._feedback(group, q[:, group.indices], qd[:, group.indices])
        self._stats[1].add_(self.fault.sum())
        self._stats[7].add_(len(q))
        return self.fault

    def reset(self, q, qd, mask=None):
        """Project only selected reset states and initialize their branch references.

        Invalid/nonfinite or unsafe projected linkage poses fall back to neutral.
        Velocities are preserved except on axes whose reset position changed.
        Full-size inputs and a boolean mask allow reset inside a CUDA graph.
        """
        selected = self._all_mask if mask is None else mask
        position, velocity = q.clone(), qd.clone()
        self.fault.logical_and_(~selected)
        self._direct_fault.logical_and_(~selected)
        self.torque.copy_(torch.where(selected[:, None], 0.0, self.torque))
        for group in self.groups:
            idx = group.indices
            original = q[:, idx]
            neutral = torch.zeros_like(original)
            # Clear branch history before selecting reset roots. Reference then
            # records the actual projected pose, never the command target.
            result = group.project(original, neutral, reference=neutral)
            if group.kind == "waist":
                # A geometric projection can end exactly on the motor dead-center
                # boundary. Starting there with zero velocity bypasses the motor
                # overspeed check and amplifies finite PD effort catastrophically.
                # Keep resets 1 mrad inside the neutral-to-pose ray; this does not
                # restrict online feedback gains or change command projection.
                margin = 1e-3
                length = result.q.norm(dim=-1, keepdim=True).clamp_min(margin)
                outward = result.q * (1 + margin / length)
                interior = waist_inverse(outward, neutral).valid
                inset_q = result.q * (1 - margin / length).clamp_min(0)
                inset = waist_inverse(inset_q, neutral)
                inset = inset._replace(valid=inset.valid & result.valid)
                result = _choose(interior, result, inset)
            gain = _inverse_gain(matrix_inverse(result.J))
            safe = result.valid & torch.isfinite(gain)
            fallback = group.project(neutral, neutral, reference=neutral)
            result = _choose(safe, result, fallback)
            changed = (result.q != original) | ~torch.isfinite(original)
            position[:, idx] = torch.where(selected[:, None], result.q, original)
            velocity[:, idx] = torch.where(selected[:, None] & changed, 0.0, qd[:, idx])
            group.reference.copy_(
                torch.where(selected[:, None], result.motor, group.reference)
            )
            group.fault.logical_and_(~selected)
            group.projected.logical_and_(~selected)
            for tensor in (
                group.motor_velocity,
                group.motor_computed,
                group.motor_applied,
            ):
                tensor.copy_(torch.where(selected[:, None], 0.0, tensor))
            group.saturated.logical_and_(~selected[:, None])
            group.overspeed.logical_and_(~selected[:, None])
            group.inverse_gain.copy_(torch.where(selected, 0.0, group.inverse_gain))
        self.delay.reset(position, selected)
        return position, velocity

    def metrics(self):
        group_samples = self._stats[4].clamp_min(1)
        motor_samples = self._stats[5].clamp_min(1)
        return {
            "projection_rate": self._stats[0] / group_samples,
            "fault_rate": self._stats[1] / self._stats[7].clamp_min(1),
            "saturation_rate": self._stats[2] / motor_samples,
            "overspeed_rate": self._stats[3] / motor_samples,
            "max_inverse_gain": self._stats[6].clone(),
        }

    def clear_metrics(self):
        self._stats.zero_()
