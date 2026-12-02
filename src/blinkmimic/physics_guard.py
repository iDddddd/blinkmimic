"""Isolate numerical failures before the next MuJoCo collision pass.

These are simulation validity bounds, not actuator clamps: 100 rad/s is over
five times the fastest configured F1 motor speed. Valid substeps are untouched.
Faulty transitions must be terminated and excluded from world-model targets.
"""
import torch


VALIDITY_LIMITS = {"max_abs_qvel": 100.0, "max_abs_qpos": 1000.0, "max_abs_qacc": 1e6}


class PhysicsGuard:
    def __init__(self, qpos, qvel, qacc, warmstart):
        self.qpos, self.qvel = qpos, qvel
        self.qacc, self.warmstart = qacc, warmstart
        self.last_qpos = qpos.clone()
        self.failed = torch.zeros(qpos.shape[0], dtype=torch.bool, device=qpos.device)

    def begin(self):
        self.failed.zero_()
        self.last_qpos.copy_(self.qpos)

    def check(self):
        bad = (~torch.isfinite(self.qpos).all(-1)
               | ~torch.isfinite(self.qvel).all(-1)
               | ~torch.isfinite(self.qacc).all(-1)
               | ~torch.isfinite(self.warmstart).all(-1)
               | (self.qvel.abs().amax(-1) > VALIDITY_LIMITS["max_abs_qvel"])
               | (self.qpos.abs().amax(-1) > VALIDITY_LIMITS["max_abs_qpos"])
               | (self.qacc.abs().amax(-1) > VALIDITY_LIMITS["max_abs_qacc"]))
        self.failed.logical_or_(bad)
        mask = self.failed[:, None]
        # Preserve the last successful physical pose, then hold faulty worlds
        # stationary until the normal policy-step reset. Never feed the escaped
        # coordinates into another broadphase or keep the poisoned warm start.
        self.qpos.copy_(torch.where(mask, self.last_qpos, self.qpos))
        self.qvel.copy_(torch.where(mask, 0.0, self.qvel))
        self.qacc.copy_(torch.where(mask, 0.0, self.qacc))
        self.warmstart.copy_(torch.where(mask, 0.0, self.warmstart))
        self.last_qpos.copy_(self.qpos)
