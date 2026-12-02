"""Native rendering/player adapters for the shared closed-chain state solver."""
import numpy as np
import torch

from ..f1.f1_constants import JOINT_NAMES
from .mechanics import BALL_NAMES, DRIVE_NAMES, ClosedChainIK


def addresses(model, names, field, width=1, prefix=''):
    first = getattr(model, field)[[model.joint(prefix + n).id for n in names]]
    return first if width == 1 else first[:, None] + np.arange(width)


class NativeMotorPD:
    def __init__(self, model, actuator_ids):
        self.ik = ClosedChainIK('cpu', torch.float32)
        self.aids = actuator_ids
        self.dq = addresses(model, DRIVE_NAMES, 'jnt_qposadr', prefix='robot/')
        self.dv = addresses(model, DRIVE_NAMES, 'jnt_dofadr', prefix='robot/')
        self.bq = addresses(model, BALL_NAMES, 'jnt_qposadr', 4, 'robot/')
        self.bv = addresses(model, BALL_NAMES, 'jnt_dofadr', 3, 'robot/')
        self.commands = self.projections = self.faults = 0

    def reset(self, data, q, qd):
        state = self.ik.reset_state(torch.as_tensor(q[None], dtype=torch.float32),
                                    torch.as_tensor(qd[None], dtype=torch.float32))
        if not state.valid.item():
            raise ValueError('Cannot initialize a consistent closed-chain reference pose')
        data.qpos[self.dq] = data.ctrl[self.aids] = state.motor[0].numpy()
        data.qvel[self.dv] = state.motor_vel[0].numpy()
        data.qpos[self.bq] = state.ball[0].numpy()
        data.qvel[self.bv] = state.ball_vel[0].numpy()
        return state.q[0].numpy(), state.qd[0].numpy()

    def command(self, data, target):
        s = self.ik.command(torch.as_tensor(target[None], dtype=torch.float32))
        self.commands += 1
        if not s.valid.item():
            self.faults += 1
            raise RuntimeError('Invalid closed-chain motor position command; previous command held')
        self.projections += int(s.projected.item())
        data.ctrl[self.aids] = s.motor[0].numpy()


def recording_qpos_addresses(model, prefix='robot/'):
    """Portable packed ordering; omit terrain/chair state and scene-dependent offsets."""
    output = addresses(model, JOINT_NAMES, 'jnt_qposadr', prefix=prefix)
    other_drives = [n for n in DRIVE_NAMES if n not in JOINT_NAMES]
    motor = addresses(model, other_drives, 'jnt_qposadr', prefix=prefix)
    balls = addresses(model, BALL_NAMES, 'jnt_qposadr', 4, prefix)
    return np.concatenate((output, motor, balls.ravel()))


def reference_recording_qpos(q):
    ik = ClosedChainIK('cpu', torch.float32)
    extra = [i for i, n in enumerate(DRIVE_NAMES) if n not in JOINT_NAMES]
    clips = []
    for part in torch.as_tensor(q, dtype=torch.float32).split(256):
        state = ik.reset_state(part, torch.zeros_like(part))
        if not state.valid.all():
            raise ValueError('Invalid closed-chain reference pose in recording')
        clips.append(torch.cat((state.q, state.motor[:, extra], state.ball.flatten(1)), -1))
    return torch.cat(clips).numpy()
