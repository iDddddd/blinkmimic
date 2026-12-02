"""Left-right (sagittal-plane) mirror of states, actions and sim context, for world-model data augmentation.

The mirror is the reflection M = diag(1, -1, 1) of the world y axis: positions and linear velocities
map to M x, rotations to M R M, angular velocities (pseudo-vectors) to -M w, and joints to their
left/right partner. Signs default to flipping roll/yaw; RobotSpec overrides
handle robots whose joint axes differ from their names.
"""

from __future__ import annotations

import torch

from .dr import mass_body_names
from .robot import RobotSpec

_FLIP_TYPES = ("roll", "yaw")


class Mirror:
    def __init__(self, robot: RobotSpec, xi_slices: dict, device: str):
        names = list(robot.joint_names)
        perm, sign = [], []
        for n in names:
            partner = n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
            perm.append(names.index(partner))
            sign.append(robot.mirror_signs.get(n, -1.0 if any(f"_{t}_" in n for t in _FLIP_TYPES) else 1.0))
        self.perm = torch.tensor(perm, device=device)
        self.sign = torch.tensor(sign, device=device)
        self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device))
        self.xi_slices = xi_slices
        unknown = set(xi_slices) - {"friction", "joint_offset", "com", "body_mass", "joint_coulomb", "joint_viscous", "action_delay", "chair"}
        assert not unknown, f"mirror of sim-context entries {unknown} not defined"
        self.context_perms = {}
        delay = robot.actuation if robot.actuation is not None else robot.command_delay
        for key in ("joint_coulomb", "joint_viscous"):
            if key in xi_slices:
                self.context_perms[key] = self.perm
        for key, names in (("body_mass", mass_body_names(robot) if "body_mass" in xi_slices else []),
                           ("action_delay", [g["name"] for g in delay["delay_groups"]]
                            if "action_delay" in xi_slices else [])):
            if names:
                partners = [n.replace("left_", "@").replace("right_", "left_").replace("@", "right_") for n in names]
                self.context_perms[key] = torch.tensor([names.index(n) for n in partners], device=device)

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

    def state(self, S):
        p, R, v, w, q, qd = S
        M = self.M
        return (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out = xi.clone()
        sl = self.xi_slices["joint_offset"]
        out[..., sl] = self.joints(xi[..., sl])
        c = self.xi_slices["com"]
        out[..., c.start + 1] = -xi[..., c.start + 1]  # lateral COM offset
        for key, perm in self.context_perms.items():
            sl = self.xi_slices[key]
            out[..., sl] = xi[..., sl][..., perm]
        if "chair" in self.xi_slices:
            start = self.xi_slices["chair"].start
            out[..., start + 1] = -xi[..., start + 1]
            out[..., start + 4] = -xi[..., start + 4]
        return out
