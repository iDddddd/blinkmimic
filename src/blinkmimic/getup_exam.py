"""Independent, randomized lying-start exam; never reset or replace a failed trial."""
import gc
from contextlib import contextmanager
import random

import numpy as np
import torch

from .getup_schedule import ATTEMPTS, CLIPS, EXAM_VERSION, MOTOR_TORQUE_TASKS, restore_eval_weight, saved_objective
from .getup_phase import HEIGHT_TOLERANCE, HOLD_STEPS


class ExamScores:
    """Accumulate endpoint samples on device. Failure reasons may overlap among survivors."""
    def __init__(self, target_height):
        self.target = target_height
        self.closed = torch.zeros_like(target_height, dtype=torch.bool)
        self.end = self.closed.clone()
        self.terminated = self.closed.clone()
        self.timeout = self.closed.clone()
        self.nonfinite = self.closed.clone()
        self.height_ok = ~self.closed
        self.ticks = torch.zeros_like(target_height, dtype=torch.long)

    def check_action(self, action):
        bad = ~torch.isfinite(action).all(-1)
        self.nonfinite |= ~self.closed & bad
        self.closed |= bad
        return torch.where(bad[:, None], 0., action)

    def step(self, done, term, at_end):
        first = done & ~self.closed
        self.terminated |= first & term
        self.timeout |= first & ~term & ~at_end
        self.end |= first & ~term & at_end
        self.closed |= done

    def measure(self, tail, z):
        self.ticks += tail.long()
        self.height_ok &= ~tail | ((z >= self.target - HEIGHT_TOLERANCE) & (z <= self.target + HEIGHT_TOLERANCE))
        self.nonfinite |= tail & ~torch.isfinite(z)

    def report(self, select):
        alive = self.end & ~self.nonfinite
        gates = {'incomplete_tail': self.ticks == HOLD_STEPS, 'height': self.height_ok}
        passed = torch.stack(list(gates.values())).all(0) & alive
        count = lambda mask: int((select & mask).sum().item())
        failures = {key: count(alive & ~ok) for key, ok in gates.items()}
        failures.update(termination=count(self.terminated), early_timeout=count(self.timeout),
                        nonfinite=count(self.nonfinite), missing_endpoint=count(~self.closed))
        return {'attempts': int(select.sum().item()), 'survived': count(alive), 'stood': count(passed), 'failures': failures}


@contextmanager
def _exam_rng(seed, device):
    # Scope construction as well as rollouts: startup randomization samples once per world.
    py, npstate = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.device(device)]):
            random.seed(seed); np.random.seed(seed % (2**32)); torch.random.default_generator.manual_seed(seed)
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
                yield
    finally:
        random.setstate(py); np.random.set_state(npstate)


@torch.no_grad()
def run_exam(robot, motion, mdp, policy, hist, goal_frames, device, seed):
    """One synchronous batch using the frozen checkpoint policy and independent random streams."""
    if robot.name not in MOTOR_TORQUE_TASKS or set(motion.names) != set(CLIPS) or len(motion.names) != len(CLIPS):
        raise ValueError('Get-up exam needs both configured lying clips and the linkage F1')
    if mdp.getup is None:
        raise ValueError('Get-up exam requires the get-up training termination rules')
    with _exam_rng(seed, device):
        try:
            return _rollout(robot, motion, mdp, policy, hist, goal_frames, device)
        finally:
            # TrackingSim and DomainRandomizer own each other. Drop the short-lived simulator
            # (including its Warp allocations) before the next training iteration.
            gc.collect()


def _rollout(robot, motion, mdp, policy, hist, goal_frames, device):
    from .env import TrackingSim, make_sim

    n = len(CLIPS) * ATTEMPTS
    env = TrackingSim(make_sim(robot), n, robot, motion, mdp, device, eval_mode=True, randomize=True)
    ids = torch.arange(n, device=device)
    clips = ids % len(CLIPS)
    # Clip indices on the scoring rig match the motion library, including reversed input order.
    start = mdp.getup.exam_start[clips]
    end = motion.clip_end[clips]
    env.reset(ids, start)
    remaining = end - start
    max_steps = int(remaining.max().item())
    tail_start = int(remaining.min().item()) - HOLD_STEPS
    scores = ExamScores(mdp.getup.stand_z[clips])
    history = None
    for i in range(max_steps):
        o = env.observe().unsqueeze(1)
        history = o.expand(-1, hist, -1) if history is None else torch.cat((history[:, 1:], o), 1)
        out = env.step(scores.check_action(policy(history, motion.goal(env.f, goal_frames))))
        first = ~scores.closed
        scores.step(out['done'], out['term'], env.f == end)
        if i >= tail_start:
            tail = first & (env.f > end - HOLD_STEPS) & (env.f <= end)
            scores.measure(tail, out['s1'][:, 2])  # post-step pelvis z, before any reset
        # Finished worlds remain isolated and their later frames never enter the score.
        if (i + 1) % 16 == 0 and scores.closed.all().item():
            break
        env.f = torch.minimum(env.f, end - 1)
    return {name: scores.report(clips == c) for c, name in enumerate(motion.names)}


def main():
    """Score the exported/EMA actor from either a historical or a curriculum checkpoint."""
    import argparse
    import json
    from pathlib import Path
    from . import networks, rotations
    from .dr import XiLayout
    from .kinematics import Kinematics
    from .mdp import MDP, RewardCfg
    from .motor_effort import motor_torque_config
    from .f1_linkage.config import validate_motor_pd_snapshot
    from .motion import MotionLib
    from .networks import Policy, policy_kwargs
    from .robot import get_robot, without_pushes
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--motion_dir', default='data/motions/lie_f1')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = {'exam_version': EXAM_VERSION, 'seed': args.seed, 'motion_dir': args.motion_dir, 'policies': {}}
    dev = 'cuda:0'
    torch.backends.cuda.matmul.allow_tf32 = True
    for path in args.checkpoints:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        cfg = ck['args']
        if cfg['robot'] not in MOTOR_TORQUE_TASKS or cfg.get('chairs'):
            raise ValueError('Exam requires F1 linkage policies without chairs')
        robot = get_robot(cfg['robot'])
        validate_motor_pd_snapshot(cfg, robot.actuation)
        if cfg.get('disable_pushes'):
            robot = without_pushes(robot)
        kin = Kinematics(robot, dev)
        motion = MotionLib.from_dir(args.motion_dir, robot, kin, dev)
        layout = XiLayout(robot, dev)
        objective = (dict(**saved_objective(cfg), **motor_torque_config(cfg)) if cfg.get('getup_torque_curriculum')
                     else dict(motor_torque_scope='full_body', motor_torque_weight=.1))
        mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing,
                  cfg=RewardCfg(getup_torque_curriculum=True, **objective))
        if cfg.get('getup_torque_curriculum'):
            restore_eval_weight(mdp, ck)
        rotations.ELEMENTWISE = cfg.get('fused_rot', False)
        networks.AMP_DTYPE = torch.bfloat16 if cfg.get('amp') == 'bf16' else None
        h, k = cfg['hist'], cfg['goal_frames']
        widths = lambda key: tuple(map(int, cfg[key].split(',')))
        pi = Policy(mdp.obs_dim, motion.goal_dim(k), robot.num_joints, hist=h,
                    enc_hidden=widths('enc_hidden'), dec_hidden=widths('dec_hidden'), **policy_kwargs(cfg, robot)).to(dev)
        pi.load_state_dict(ck['pi']); pi.eval()
        report = run_exam(robot, motion, mdp, pi, h, k, dev, args.seed)
        result['policies'][str(path)] = report
        print(json.dumps({str(path): report}, indent=2), flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
