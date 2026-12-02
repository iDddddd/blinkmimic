"""Map the 25 policy coordinates onto a closed-chain MuJoCo-Warp plant."""

import torch
import warp as wp

from .mechanics import BALL_NAMES, DRIVE_NAMES, ClosedChainIK
from ..f1.f1_constants import JOINT_NAMES


class MotorPDPlant:
    def __init__(self, sim, robot, num_envs, device):
        self.sim, self.robot = sim, robot
        self.ik = ClosedChainIK(device)
        m = sim.mj_model

        def indices(values):
            return torch.tensor(values, dtype=torch.long, device=device)

        def addresses(names, field, width=1):
            return indices(
                [int(getattr(m.joint("robot/" + n), field)[0]) + k for n in names for k in range(width)]
            )

        self.output_qadr = addresses(JOINT_NAMES, "qposadr")
        self.output_vadr = addresses(JOINT_NAMES, "dofadr")
        self.drive_qadr = addresses(DRIVE_NAMES, "qposadr")
        self.drive_vadr = addresses(DRIVE_NAMES, "dofadr")
        self.ball_qadr = addresses(BALL_NAMES, "qposadr", 4)
        self.ball_vadr = addresses(BALL_NAMES, "dofadr", 3)
        self.drive_ids = indices([robot.joint_names.index(n) for n in DRIVE_NAMES])
        self.actuator_ids = indices([m.actuator("robot/" + n).id for n in DRIVE_NAMES])
        self.force = wp.to_torch(sim.wp_data.actuator_force)
        self.velocity = wp.to_torch(sim.wp_data.actuator_velocity)
        self.held = torch.zeros(num_envs, 25, device=device)
        self.fault = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.counts = torch.zeros(3, dtype=torch.long, device=device)

    def output_q(self):
        return self.sim.data.qpos[:, self.output_qadr]

    def output_vel(self):
        return self.sim.data.qvel[:, self.output_vadr]

    def apply(self, target):
        s = self.ik.command(target)
        self.fault.logical_or_(~s.valid)
        self.held.copy_(torch.where(self.fault[:, None], self.held, s.motor))
        self.robot.set_joint_position_target(self.held, joint_ids=self.drive_ids)
        self.counts[0].add_(len(target))
        self.counts[1].add_((s.projected & s.valid).sum())
        self.counts[2].add_((~s.valid).sum())

    def reset(self, q, qd, selection):
        s = self.ik.reset_state(q, qd)
        # Bad rows are staged at the neutral closed configuration for termination.
        good = s.valid[:, None]
        motor = torch.where(good, s.motor, 0.0)
        ball = torch.where(good[..., None], s.ball, 0.0)
        ball[..., 0] = torch.where(good, ball[..., 0], 1.0)
        masked = selection.dtype == torch.bool

        def put(buf, cols, values):
            if masked:
                buf[:, cols] = torch.where(selection[:, None], values, buf[:, cols])
            else:
                buf[selection[:, None], cols] = values

        data = self.sim.data
        put(data.qpos, self.output_qadr, torch.where(good, s.q, 0.0))
        put(data.qvel, self.output_vadr, torch.where(good, s.qd, 0.0))
        put(data.qpos, self.drive_qadr, motor)
        put(data.qvel, self.drive_vadr, torch.where(good, s.motor_vel, 0.0))
        put(data.qpos, self.ball_qadr, ball.flatten(1))
        put(data.qvel, self.ball_vadr, torch.where(good, s.ball_vel.flatten(1), 0.0))
        put(data.ctrl, self.actuator_ids, motor)
        put(self.robot.data.joint_pos_target, self.drive_ids, motor)
        if masked:
            self.held.copy_(torch.where(selection[:, None], motor, self.held))
            self.fault.copy_(torch.where(selection, ~s.valid, self.fault))
        else:
            self.held[selection] = motor
            self.fault[selection] = ~s.valid

    def metrics(self):
        denom = self.counts[0].clamp_min(1)
        return {"projection_rate": self.counts[1] / denom, "fault_rate": self.counts[2] / denom}

    def clear_metrics(self):
        self.counts.zero_()
