"""Grouped physics-step command delays with fixed-size, capturable state."""

import torch


class CommandDelay:
    def __init__(self, config, num_envs, device, dtype=torch.float32, *, randomize=False):
        names = config.get("joint_names25", config.get("joint_names"))
        groups = config.get("delay_groups", [{"name": "all", "joint_names": names}])
        self.low, self.high = config.get("delay_step_range", (0, 0))
        if not (isinstance(self.low, int) and isinstance(self.high, int) and 0 <= self.low <= self.high <= 4):
            raise ValueError("Command delay range must be integer physics steps within [0, 4]")
        mapping = [-1] * len(names)
        for group_id, group in enumerate(groups):
            for name in group["joint_names"]:
                index = names.index(name)
                if mapping[index] != -1:
                    raise ValueError("Command delay groups must not overlap")
                mapping[index] = group_id
        if -1 in mapping:
            raise ValueError("Command delay groups must cover every controlled joint")
        self.group_ids = torch.tensor(mapping, device=device)
        self.steps = torch.zeros(num_envs, len(groups), dtype=torch.long, device=device)
        self.history = torch.zeros(num_envs, self.high + 1, len(names), device=device, dtype=dtype)
        self.enabled = randomize and self.high > 0

    def seed(self, target, mask):
        """Fill only reset worlds with the command held before their first action."""
        self.history.copy_(torch.where(mask[:, None, None], target[:, None, :], self.history))

    def reset(self, target, mask):
        sampled = (torch.randint(self.low, self.high + 1, self.steps.shape, device=self.steps.device)
                   if self.enabled else torch.zeros_like(self.steps))
        self.steps.copy_(torch.where(mask[:, None], sampled, self.steps))
        self.seed(target, mask)

    def apply(self, target):
        if not self.enabled:
            return target
        self.history.copy_(torch.cat((target[:, None, :], self.history[:, :-1, :]), dim=1))
        lag = self.steps[:, self.group_ids]
        return self.history.gather(1, lag[:, None, :]).squeeze(1)
