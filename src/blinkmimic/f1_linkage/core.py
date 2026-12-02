"""F1 equivalent transmissions, ported from unchanged slover/*.cc.

J is joint_by_motor. Float64 uses the C++ residual threshold 1e-11;
float32 uses 3e-6 for mm-scaled constraint roundoff. Torch geometry has no
IsaacSim dependency; CUDA projection uses a Warp kernel with device branches.
"""

import math
from functools import lru_cache
from typing import Any, NamedTuple

import warp as wp
import torch


class Solution(NamedTuple):
    """Finite numeric buffers plus explicit validity/projection masks per batch row."""

    q: torch.Tensor
    motor: torch.Tensor
    J: torch.Tensor
    valid: torch.Tensor
    projected: torch.Tensor


def _safe(x):
    return torch.where(torch.isfinite(x), x, torch.zeros_like(x))


def _divide(a, b, threshold=1e-12):
    return a / torch.where(b.abs() > threshold, b, torch.ones_like(b))


def matrix_inverse(J: torch.Tensor) -> torch.Tensor:
    """Finite arithmetic even on singular inputs; caller must check validity."""
    if J.shape[-1] == 1:
        return _divide(torch.ones_like(J), J)
    a, b, c, d = J[..., 0, 0], J[..., 0, 1], J[..., 1, 0], J[..., 1, 1]
    return _divide(
        torch.stack((d, -b, -c, a), -1), (a * d - b * c).unsqueeze(-1)
    ).reshape_as(J)


def _mv(A, x):
    return (A @ x.unsqueeze(-1)).squeeze(-1)


def _inverse_gain(inv):
    """Bound both velocity and effort component amplification."""
    return torch.maximum(inv.abs().sum(-1).amax(-1), inv.abs().sum(-2).amax(-1))


@lru_cache(maxsize=None)
def _waist_constants(device, dtype, feedback):
    low = torch.tensor([-0.157, -math.pi / 12], device=device, dtype=dtype)
    high = torch.tensor([0.4361111111111111, math.pi / 12], device=device, dtype=dtype)
    if feedback:
        margin = torch.tensor(
            [math.radians(4), math.radians(8)], device=device, dtype=dtype
        )
        low, high = low - margin, high + margin
    return low, high, torch.tensor([1.0, -1.0], device=device, dtype=dtype)


def waist_inverse(
    q: torch.Tensor, reference: torch.Tensor, feedback: bool = False
) -> Solution:
    """Infer nearest-reference hardware motor roots and analytic dq/dtheta.

    Feedback uses the C++ expanded limits and is never projected or clipped.
    Final axes must be [pitch, roll] and [left_motor, right_motor].
    """
    finite = torch.isfinite(q).all(-1) & torch.isfinite(reference).all(-1)
    joint_pose = _safe(q)
    ref = _safe(reference)
    low, high, side = _waist_constants(q.device, q.dtype, feedback)
    valid = finite & ((joint_pose >= low) & (joint_pose <= high)).all(-1)
    p, r = joint_pose.unbind(-1)
    cp, sp, cr, sr = p.cos(), p.sin(), r.cos(), r.sin()
    z = 47 + 58.5 * sr.unsqueeze(-1) * side
    x = -21 * cp.unsqueeze(-1) + z * sp.unsqueeze(-1)
    y = 58.5 * cr.unsqueeze(-1) * side
    joint_z = 21 * sp.unsqueeze(-1) + z * cp.unsqueeze(-1)
    offset_x, offset_y, offset_z = x + 55, y - side * 58.5, joint_z + 43
    A = -21 * offset_x + 47 * offset_z
    B = 47 * offset_x + 21 * offset_z
    target = (
        offset_x.square() + offset_y.square() + offset_z.square() + 2650 - 4874
    ) / 2
    magnitude = torch.hypot(A, B)
    valid &= (
        (magnitude > 1e-12)
        & (target >= -magnitude - 1e-10)
        & (target <= magnitude + 1e-10)
    ).all(-1)
    phase = torch.atan2(B, A)
    delta = torch.acos(_divide(target, magnitude).clamp(-1, 1))
    reference_geometric = ref * side
    plus = phase + delta
    minus = phase - delta

    # C++ round is away from zero at half-integers; nearest branch otherwise.
    def nearest(base):
        turns = (reference_geometric - base) / (2 * math.pi)
        rounded = turns.sign() * torch.floor(turns.abs() + 0.5)
        return base + rounded * (2 * math.pi)

    plus, minus = nearest(plus), nearest(minus)
    geometric_motor = torch.where(
        (plus - reference_geometric).abs() <= (minus - reference_geometric).abs(),
        plus,
        minus,
    )
    motor = geometric_motor * side
    motor_x = -55 - 21 * geometric_motor.cos() + 47 * geometric_motor.sin()
    motor_z = -43 + 21 * geometric_motor.sin() + 47 * geometric_motor.cos()
    error_x, error_y, error_z = x - motor_x, y - side * 58.5, joint_z - motor_z

    def dot(dx, dy, dz):
        return 2 * (error_x * dx + error_y * dy + error_z * dz) / 4874

    a = dot(
        21 * sp.unsqueeze(-1) + z * cp.unsqueeze(-1),
        0,
        21 * cp.unsqueeze(-1) - z * sp.unsqueeze(-1),
    )
    b = dot(
        side * 58.5 * cr.unsqueeze(-1) * sp.unsqueeze(-1),
        -side * 58.5 * sr.unsqueeze(-1),
        side * 58.5 * cr.unsqueeze(-1) * cp.unsqueeze(-1),
    )
    motor_derivative = -side * dot(
        21 * geometric_motor.sin() + 47 * geometric_motor.cos(),
        0,
        21 * geometric_motor.cos() - 47 * geometric_motor.sin(),
    )
    det = a[..., 0] * b[..., 1] - b[..., 0] * a[..., 1]
    flat = torch.stack(
        (
            -b[..., 1] * motor_derivative[..., 0],
            b[..., 0] * motor_derivative[..., 1],
            a[..., 1] * motor_derivative[..., 0],
            -a[..., 0] * motor_derivative[..., 1],
        ),
        -1,
    )
    J = _divide(flat, det.unsqueeze(-1)).reshape(*q.shape[:-1], 2, 2)
    jacobian_determinant = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    residual = (
        ((error_x.square() + error_y.square() + error_z.square() - 4874) / 4874)
        .abs()
        .amax(-1)
    )
    tolerance = 1e-11 if q.dtype == torch.float64 else 3e-6
    valid &= (
        (det.abs() > 1e-8)
        & (jacobian_determinant.abs() > 1e-8)
        & (residual <= tolerance)
        & torch.isfinite(J).all(-1).all(-1)
    )
    return Solution(joint_pose, _safe(motor), _safe(J), valid, torch.zeros_like(valid))


def _choose(mask, a, b):
    return Solution(
        *(
            torch.where(mask.reshape(*mask.shape, *([1] * (x.ndim - mask.ndim))), x, y)
            for x, y in zip(a, b)
        )
    )


def waist_project(
    requested: torch.Tensor,
    current: torch.Tensor,
    reference: torch.Tensor,
    *,
    _fallback: torch.Tensor | None = None,
) -> Solution:
    """Project only for geometric reachability, matching the hardware C++ solver."""
    if requested.device.type == "cuda":
        result = _waist_project_cuda(requested, current, reference)
        if _fallback is not None:
            _fallback.copy_(
                ~waist_inverse(
                    _safe(requested).clamp(
                        *_waist_constants(requested.device, requested.dtype, False)[:2]
                    ),
                    reference,
                ).valid
            )
        return result
    low, high, _ = _waist_constants(requested.device, requested.dtype, False)
    target = _safe(requested).clamp(low, high)
    result = waist_inverse(target, reference)
    input_valid = torch.isfinite(requested).all(-1) & torch.isfinite(current).all(-1)
    projected = (target != requested).any(-1) | ~result.valid
    result = result._replace(projected=projected, valid=result.valid & input_valid)
    needs = ~result.valid & input_valid
    if _fallback is not None:
        _fallback.copy_(needs)
    # CPU deployment has no device synchronization or graph capture; retain
    # the hardware solver's common direct-success fast path there.
    if requested.device.type == "cpu" and not bool(needs.any()):
        return result
    start = _safe(current).clamp(low, high)
    anchor = waist_inverse(start, reference)
    outside = (start != current).any(-1)
    neutral = waist_inverse(torch.zeros_like(start), reference)
    fallback = ~anchor.valid & outside
    start = torch.where(fallback.unsqueeze(-1), torch.zeros_like(start), start)
    anchor = _choose(fallback, neutral, anchor)
    fractions = torch.arange(1, 65, device=target.device, dtype=target.dtype) / 64
    candidates_q = start[:, None] + fractions[None, :, None] * (target - start)[:, None]
    candidates = waist_inverse(candidates_q, reference[:, None].expand_as(candidates_q))
    first_invalid = torch.where(
        ~candidates.valid, torch.arange(64, device=target.device), 64
    ).amin(-1)
    lo = first_invalid.to(target.dtype) / 64
    hi = (first_invalid + 1).clamp_max(64).to(target.dtype) / 64
    rows = torch.arange(len(requested), device=target.device)
    prior_index = (first_invalid - 1).clamp_min(0)
    prior = Solution(*(value[rows, prior_index] for value in candidates))
    best = _choose(first_invalid > 0, prior, anchor)
    for _ in range(50 if requested.dtype == torch.float64 else 26):
        mid = (lo + hi) / 2
        candidate = waist_inverse(
            start + mid.unsqueeze(-1) * (target - start), reference
        )
        accept = anchor.valid & candidate.valid
        best = _choose(accept, candidate, best)
        lo = torch.where(accept, mid, lo)
        hi = torch.where(~candidate.valid, mid, hi)
    best = best._replace(
        projected=torch.ones_like(best.valid), valid=best.valid & anchor.valid
    )
    return _choose(needs, best, result)


_THETA0 = math.radians(76.656)


def _output(theta):
    bx = 52 * theta.cos() - 277.915
    by = 52 * theta.sin()
    distance = torch.hypot(bx, by)
    cosine = _divide(distance.square() + 45**2 - 278.2**2, 2 * distance * 45)
    tol = 64 * torch.finfo(theta.dtype).eps
    valid = (cosine.abs() < 1 - tol) & torch.isfinite(cosine)
    return torch.atan2(by, bx) + torch.acos(cosine.clamp(-1, 1)), valid


def ankle_forward(motor: torch.Tensor, *, _phi0=None) -> Solution:
    """Map motor radians onto the CAD physical assembly branch without motor stops."""
    finite = torch.isfinite(motor).all(-1)
    safe = _safe(motor)
    theta = _THETA0 + safe
    phi, valid = _output(theta)
    phi0 = _output(torch.full_like(theta, _THETA0))[0] if _phi0 is None else _phi0
    sine = (phi - theta).sin()
    den = 277.915 * phi.sin() - 52 * sine
    J = -(52 / 45) * _divide(277.915 * theta.sin() - 45 * sine, den)
    q = torch.remainder(phi0 - phi + math.pi, 2 * math.pi) - math.pi
    valid = finite & (
        valid
        & (theta > 0)
        & (theta < math.pi)
        & (den.abs() > 277.915e-12)
        & (J > 1e-12)
        & torch.isfinite(J)
    ).all(-1)
    return Solution(
        _safe(q), safe, torch.diag_embed(_safe(J)), valid, torch.zeros_like(valid)
    )


def ankle_inverse(q: torch.Tensor, *, _phi0=None) -> Solution:
    """Invert the ankle physical branch, rejecting periodic/alternate-branch aliases."""
    finite = torch.isfinite(q).all(-1)
    safe = _safe(q)
    phi0 = _output(torch.full_like(q, _THETA0))[0] if _phi0 is None else _phi0
    phi = phi0 - safe
    cx = 277.915 + 45 * phi.cos()
    cy = 45 * phi.sin()
    radius = torch.hypot(cx, cy)
    cosine = _divide(radius.square() + 52**2 - 278.2**2, 2 * radius * 52)
    tol = 64 * torch.finfo(q.dtype).eps
    theta = torch.atan2(cy, cx) + torch.acos(cosine.clamp(-1, 1))
    motor = torch.where(safe == 0, torch.zeros_like(theta), theta - _THETA0)
    s = ankle_forward(motor, _phi0=_phi0)
    tolerance = 1e-10 if q.dtype == torch.float64 else 3e-6
    valid = (
        s.valid
        & finite
        & (
            (safe.abs() < math.pi)
            & (cosine.abs() < 1 - tol)
            & ((s.q - safe).abs() <= tolerance)
        ).all(-1)
    )
    return s._replace(q=safe, valid=valid)


def ankle_project(
    q: torch.Tensor, low: float = -math.pi / 3, high: float = math.pi / 4
) -> Solution:
    """Intersect supplied joint stops with mapped motor stops of -24 to +39 degrees."""
    lower = ankle_forward(torch.full_like(q, math.radians(-24))).q.clamp(min=low)
    upper = ankle_forward(torch.full_like(q, math.radians(39))).q.clamp(max=high)
    target = _safe(q).clamp(lower, upper)
    s = ankle_inverse(target)
    return s._replace(
        valid=s.valid & torch.isfinite(q).all(-1), projected=(target != q).any(-1)
    )


# CUDA's device-side branches preserve the C++ direct-success fast path without
# host scalar reads, dynamic batch compaction, or dozens of always-run IK solves.
# The Torch implementation above remains the portable CPU implementation/oracle.


@wp.func
def _warp_waist_side(p: Any, r: Any, reference: Any, side: Any):
    cp, sp, cr, sr = wp.cos(p), wp.sin(p), wp.cos(r), wp.sin(r)
    z = type(p)(47.0) + type(p)(58.5) * sr * side
    x = -type(p)(21.0) * cp + z * sp
    y = type(p)(58.5) * cr * side
    jz = type(p)(21.0) * sp + z * cp
    ox, oy, oz = x + type(p)(55.0), y - side * type(p)(58.5), jz + type(p)(43.0)
    A = -type(p)(21.0) * ox + type(p)(47.0) * oz
    B = type(p)(47.0) * ox + type(p)(21.0) * oz
    target = (ox * ox + oy * oy + oz * oz - type(p)(2224.0)) / type(p)(2.0)
    magnitude = wp.sqrt(A * A + B * B)
    good = (
        magnitude > type(p)(1e-12)
        and target >= -magnitude - type(p)(1e-10)
        and target <= magnitude + type(p)(1e-10)
    )
    divisor = magnitude
    if wp.abs(divisor) <= type(p)(1e-12):
        divisor = type(p)(1.0)
    phase = wp.atan2(B, A)
    delta = wp.acos(wp.clamp(target / divisor, -type(p)(1.0), type(p)(1.0)))
    rg = reference * side
    plus, minus = phase + delta, phase - delta
    period = type(p)(6.283185307179586)
    tp, tm = (rg - plus) / period, (rg - minus) / period
    plus += wp.sign(tp) * wp.floor(wp.abs(tp) + type(p)(0.5)) * period
    minus += wp.sign(tm) * wp.floor(wp.abs(tm) + type(p)(0.5)) * period
    angle = minus
    if wp.abs(plus - rg) <= wp.abs(minus - rg):
        angle = plus
    sm, cm = wp.sin(angle), wp.cos(angle)
    mx = -type(p)(55.0) - type(p)(21.0) * cm + type(p)(47.0) * sm
    mz = -type(p)(43.0) + type(p)(21.0) * sm + type(p)(47.0) * cm
    ex, ey, ez = x - mx, y - side * type(p)(58.5), jz - mz
    scale = type(p)(2.0) / type(p)(4874.0)
    a = scale * (
        ex * (type(p)(21.0) * sp + z * cp) + ez * (type(p)(21.0) * cp - z * sp)
    )
    b = scale * (
        ex * side * type(p)(58.5) * cr * sp
        - ey * side * type(p)(58.5) * sr
        + ez * side * type(p)(58.5) * cr * cp
    )
    d = (
        -side
        * scale
        * (
            ex * (type(p)(21.0) * sm + type(p)(47.0) * cm)
            + ez * (type(p)(21.0) * cm - type(p)(47.0) * sm)
        )
    )
    residual = wp.abs((ex * ex + ey * ey + ez * ez - type(p)(4874.0)) / type(p)(4874.0))
    return angle * side, a, b, d, residual, good


@wp.func
def _warp_waist_inverse(p: Any, r: Any, left: Any, right: Any, tolerance: Any):
    good = (
        p >= type(p)(-0.157)
        and p <= type(p)(0.4361111111111111)
        and r >= type(p)(-0.2617993877991494)
        and r <= type(p)(0.2617993877991494)
    )
    ml, a0, b0, d0, e0, v0 = _warp_waist_side(p, r, left, type(p)(1.0))
    mr, a1, b1, d1, e1, v1 = _warp_waist_side(p, r, right, type(p)(-1.0))
    det = a0 * b1 - b0 * a1
    divisor = det
    if wp.abs(divisor) <= type(p)(1e-12):
        divisor = type(p)(1.0)
    j00, j01, j10, j11 = (
        -b1 * d0 / divisor,
        b0 * d1 / divisor,
        a1 * d0 / divisor,
        -a0 * d1 / divisor,
    )
    good = (
        good
        and v0
        and v1
        and wp.abs(det) > type(p)(1e-8)
        and wp.abs(j00 * j11 - j01 * j10) > type(p)(1e-8)
        and wp.max(e0, e1) <= tolerance
        and wp.isfinite(j00)
        and wp.isfinite(j01)
        and wp.isfinite(j10)
        and wp.isfinite(j11)
    )
    return ml, mr, j00, j01, j10, j11, good


@wp.kernel
def _warp_waist_project_kernel(
    requested: wp.array2d(dtype=Any),
    current: wp.array2d(dtype=Any),
    reference: wp.array2d(dtype=Any),
    output_q: wp.array2d(dtype=Any),
    output_motor: wp.array2d(dtype=Any),
    output_J: wp.array3d(dtype=Any),
    output_valid: wp.array(dtype=wp.bool),
    output_projected: wp.array(dtype=wp.bool),
    iterations: int,
    tolerance: Any,
):
    i = wp.tid()
    p, r = type(tolerance)(requested[i, 0]), type(tolerance)(requested[i, 1])
    cp, cr = type(tolerance)(current[i, 0]), type(tolerance)(current[i, 1])
    left, right = type(tolerance)(reference[i, 0]), type(tolerance)(reference[i, 1])
    finite = (
        wp.isfinite(p)
        and wp.isfinite(r)
        and wp.isfinite(cp)
        and wp.isfinite(cr)
        and wp.isfinite(left)
        and wp.isfinite(right)
    )
    if not wp.isfinite(p):
        p = type(p)(0.0)
    if not wp.isfinite(r):
        r = type(r)(0.0)
    if not wp.isfinite(left):
        left = type(left)(0.0)
    if not wp.isfinite(right):
        right = type(right)(0.0)
    p = wp.clamp(p, type(p)(-0.157), type(p)(0.4361111111111111))
    r = wp.clamp(r, type(r)(-0.2617993877991494), type(r)(0.2617993877991494))
    ml, mr, j00, j01, j10, j11, good = _warp_waist_inverse(p, r, left, right, tolerance)
    projected = p != requested[i, 0] or r != requested[i, 1] or not good
    if not good and finite:
        startp = wp.clamp(cp, type(cp)(-0.157), type(cp)(0.4361111111111111))
        startr = wp.clamp(
            cr, type(cr)(-0.2617993877991494), type(cr)(0.2617993877991494)
        )
        ml, mr, j00, j01, j10, j11, anchor_good = _warp_waist_inverse(
            startp, startr, left, right, tolerance
        )
        if not anchor_good and (startp != cp or startr != cr):
            startp, startr = type(p)(0.0), type(r)(0.0)
            ml, mr, j00, j01, j10, j11, anchor_good = _warp_waist_inverse(
                startp, startr, left, right, tolerance
            )
        dp, dr = p - startp, r - startr
        # Arithmetic copies prevent Warp tuple aliases from mutating the
        # fixed segment origin when p/r are updated inside the loops.
        p = startp + type(p)(0.0)
        r = startr + type(r)(0.0)
        good = anchor_good
        if anchor_good:
            lo, hi = type(p)(0.0), type(p)(1.0)
            for step in range(1, 65):
                fraction = type(p)(step) / type(p)(64.0)
                xp, xr = startp + fraction * dp, startr + fraction * dr
                next_left, next_right, a, b, c, d, valid = _warp_waist_inverse(
                    xp, xr, left, right, tolerance
                )
                if not valid:
                    hi = fraction
                    break
                lo = fraction
                p, r, ml, mr, j00, j01, j10, j11 = (
                    xp,
                    xr,
                    next_left,
                    next_right,
                    a,
                    b,
                    c,
                    d,
                )
            for step in range(iterations):
                mid = (lo + hi) / type(p)(2.0)
                xp, xr = startp + mid * dp, startr + mid * dr
                next_left, next_right, a, b, c, d, valid = _warp_waist_inverse(
                    xp, xr, left, right, tolerance
                )
                if valid:
                    lo = mid
                    p, r, ml, mr, j00, j01, j10, j11 = (
                        xp,
                        xr,
                        next_left,
                        next_right,
                        a,
                        b,
                        c,
                        d,
                    )
                else:
                    hi = mid
    output_q[i, 0] = p
    output_q[i, 1] = r
    output_motor[i, 0] = ml
    output_motor[i, 1] = mr
    output_J[i, 0, 0] = j00
    output_J[i, 0, 1] = j01
    output_J[i, 1, 0] = j10
    output_J[i, 1, 1] = j11
    output_valid[i] = good and finite
    output_projected[i] = projected


# Warp unregisters a raw CUDA stream when an external Stream wrapper dies.
# Reuse the simulator's current wrapper during mixed Torch/Warp capture, and
# retain wrappers for standalone Torch streams for their entire lifetime.
_WARP_TORCH_STREAMS = {}


def _warp_stream_for_torch(device):
    torch_stream = torch.cuda.current_stream(device)
    current = wp.get_stream(str(device))
    if current.cuda_stream == torch_stream.cuda_stream:
        return current
    key = (device.index, torch_stream.cuda_stream)
    if key not in _WARP_TORCH_STREAMS:
        _WARP_TORCH_STREAMS[key] = wp.stream_from_torch(torch_stream)
    return _WARP_TORCH_STREAMS[key]


def _waist_project_cuda(requested, current, reference):
    wp.init()
    q = torch.empty_like(requested)
    motor = torch.empty_like(requested)
    J = torch.empty(
        (*requested.shape[:-1], 2, 2), device=requested.device, dtype=requested.dtype
    )
    valid = torch.empty(requested.shape[:-1], device=requested.device, dtype=torch.bool)
    projected = torch.empty_like(valid)
    scalar = wp.float64 if requested.dtype == torch.float64 else wp.float32
    arrays = [
        wp.from_torch(x)
        for x in (requested, current, reference, q, motor, J, valid, projected)
    ]
    wp.launch(
        _warp_waist_project_kernel,
        dim=len(requested),
        inputs=[
            *arrays,
            50 if requested.dtype == torch.float64 else 26,
            scalar(1e-11 if requested.dtype == torch.float64 else 3e-6),
        ],
        device=str(requested.device),
        stream=_warp_stream_for_torch(requested.device),
    )
    return Solution(q, motor, J, valid, projected)
