"""Clip-local F1 get-up windows on MotionLib's 50 Hz control clock."""

import torch

from .motion import CONTROL_DT
from .getup_schedule import tracking_weight

HEIGHT_TOLERANCE = .08

# Times from the complete, untrimmed references: lying exam start, release, deadline.
TIMES = {"lie_004_FBX": (15.0, 16.0, 23.0), "lie_005_FBX": (12.0, 13.0, 22.0)}
TORSO = "waist_yaw_link"  # distal to pitch/roll; its local +z points up when standing
HOLD_STEPS = round(1.0 / CONTROL_DT)
RAMP_STEPS = round(0.5 / CONTROL_DT)


class GetupPhase:
    def __init__(self, motion, tracked_bodies, cfg):
        self.torso = tracked_bodies.index(TORSO)
        dev = motion.root_p.device
        starts, deadlines = motion.clip_start.tolist(), motion.clip_end.tolist()
        deadline_masks, targets = [], []
        self.legacy = cfg.getup_legacy_posture
        self.tracking = motion.root_p.new_tensor(1.)
        lying, low_z, stand_z, freedom = [], [], [], []
        for name, first, last in zip(motion.names, starts, deadlines, strict=True):
            if name not in TIMES:
                raise ValueError(f"No get-up curriculum window for {name}")
            exam, begin, end = (round(t / CONTROL_DT) for t in TIMES[name])
            if last - first < end + HOLD_STEPS:
                raise ValueError(
                    f"{name}: expected untrimmed reference with >=1s of standing after the get-up window"
                )
            lying.append(first + exam)
            low = motion.root_p[first + exam, 2]
            high = motion.root_p[last - HOLD_STEPS + 1 : last + 1, 2].median()
            if not bool((low < 0.35) & (high > 0.7) & (high - low > 0.4)):
                raise ValueError(
                    f"{name}: expected a lying exam start and a standing final second"
                )
            low_z.append(low)
            stand_z.append(high)
            frames = torch.arange(last - first + 1, device=dev)
            deadline_masks.append(frames == end)
            targets.append(high.expand_as(frames))
            u = (torch.minimum(frames - begin, end - frames) / RAMP_STEPS).clamp(0, 1)
            freedom.append(
                u.square() * (3 - 2 * u)
            )  # smoothstep at each edge of the window
        self.deadline_mask = torch.cat(deadline_masks)
        self.target_by_frame = torch.cat(targets)
        self.exam_start = torch.tensor(lying, device=dev)
        self.stand_z = torch.stack(stand_z)
        self.freedom = torch.cat(freedom)
        counts = [
            last - first + 1 for first, last in zip(starts, deadlines, strict=True)
        ]
        self.low_z = torch.cat(
            [z.expand(n) for z, n in zip(low_z, counts, strict=True)]
        )
        self.height_span = torch.cat(
            [
                (high - low).expand(n)
                for high, low, n in zip(stand_z, low_z, counts, strict=True)
            ]
        )
        # Shared by real and imagined torque heads; update element zero IN PLACE at advancement.
        self.weights = motion.root_p.new_tensor(
            [
                cfg.motor_torque_weight,
                cfg.waist_pitch_torque_weight,
                cfg.waist_roll_torque_weight,
                cfg.ankle_pitch_torque_weight,
            ]
        )

    def set_level(self, level):
        # CUDA graphs in both real and imagined rollouts retain these tensor addresses.
        self.weights[0] = (1 + level) / 10
        self.tracking.fill_(tracking_weight(level))

    def deadline_score(self, height, f):
        # Binary forward reward; a smooth surrogate gives BPTT a height gradient on misses.
        target = self.target_by_frame[f]
        inside = (height >= target - HEIGHT_TOLERANCE) & (height <= target + HEIGHT_TOLERANCE)
        distance = ((height - target).abs() - HEIGHT_TOLERANCE).relu()
        soft = 1 / (1 + (distance / HEIGHT_TOLERANCE).square())
        return self.deadline_mask[f] * (inside.to(height.dtype) + (soft - soft.detach()))

    def posture(self, height, torso_up, f):
        rise = ((height - self.low_z[f]) / self.height_span[f]).clamp(0, 1)
        upright = (torso_up.clamp(-1, 1) + 1) * 0.5
        return (rise + upright) * 0.5
