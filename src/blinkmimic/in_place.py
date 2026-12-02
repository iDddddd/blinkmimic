"""Optional per-clip in-place costs shared by real and imagined transitions.

No observations, reference trajectories, or network dimensions are changed.
The free disk permits ordinary lateral weight transfer. The foot-spacing bonus
uses yaw-aligned lateral separation, independent of fore-aft offset and lift.
"""
from dataclasses import dataclass
import math

import torch

from .motion import CONTROL_DT
from .rotations import mv3, yaw_mat


@dataclass(frozen=True)
class InPlaceCfg:
    motions: tuple[str, ...] = ()
    position_weight: float = 1.0
    radius: float = 0.05
    position_std: float = 0.1
    foot_spacing_weight: float = 0.5
    foot_spacing_target: float = 0.1525
    foot_spacing_std: float = 0.03

    def __post_init__(self):
        if len(self.motions) != len(set(self.motions)) or any(not n for n in self.motions):
            raise ValueError('in-place motion names must be nonempty and unique')
        for key in ('position_weight', 'radius', 'position_std', 'foot_spacing_weight',
                    'foot_spacing_target', 'foot_spacing_std'):
            value = getattr(self, key)
            positive = key.endswith('_std') or key.endswith('_target')
            if not math.isfinite(value) or value < 0 or (positive and value == 0):
                raise ValueError(f'in-place {key} must be finite and {"positive" if positive else "nonnegative"}')


def add_in_place_args(parser):
    parser.add_argument('--in_place_motions', nargs='+', default=[], metavar='CLIP',
                        help='exact motion stems receiving in-place position cost and foot-spacing bonus (default: disabled)')
    parser.add_argument('--in_place_position_weight', type=float, default=1.0)
    parser.add_argument('--in_place_radius', type=float, default=0.05,
                        help='free horizontal disk radius in meters about the selected reference clip center')
    parser.add_argument('--in_place_position_std', type=float, default=0.1,
                        help='horizontal excess-distance penalty scale in meters')
    parser.add_argument('--in_place_foot_spacing_weight', type=float, default=0.5)
    parser.add_argument('--in_place_foot_spacing_target', type=float, default=0.1525,
                        help='target left-minus-right ankle link lateral separation in meters')
    parser.add_argument('--in_place_foot_spacing_std', type=float, default=0.03,
                        help='foot-spacing exponential reward scale in meters')


def in_place_config(args):
    if args.get('in_place_motions') and ('in_place_velocity_weight' in args or 'in_place_velocity_std' in args):
        raise ValueError('in-place reward changed: this checkpoint uses the removed velocity objective; '
                         'start a new run with the foot-spacing objective (policy playback is unaffected)')
    defaults = InPlaceCfg()
    return InPlaceCfg(**{key: (tuple(args.get('in_place_motions', ())) if key == 'motions'
                              else args.get('in_place_' + key, getattr(defaults, key)))
                         for key in defaults.__dataclass_fields__})


def validate_in_place_resume(saved_args, current):
    previous = in_place_config(saved_args)
    # Inactive knobs have no effect on an old run's objective.
    if previous != current and (previous.motions or current.motions):
        raise ValueError('--resume in-place reward differs from checkpoint; start a new run')


class InPlaceReward:
    def __init__(self, motion, cfg, kin):
        unknown = set(cfg.motions) - set(motion.names)
        if unknown:
            raise ValueError(f'in-place motions missing from motion directory: {sorted(unknown)}')
        self.cfg = cfg
        self.motion = motion
        tracked = [kin.body_names[i] for i in kin.tracked_idx]
        feet = ('left_ankle_roll_link', 'right_ankle_roll_link')
        if not all(name in tracked for name in feet):
            raise ValueError('in-place foot-spacing reward requires tracked left/right ankle_roll_link bodies')
        self.foot_indices = tuple(tracked.index(name) for name in feet)
        self.selected = torch.tensor([n in cfg.motions for n in motion.names],
                                     dtype=torch.bool, device=motion.root_p.device)
        self.centers = torch.zeros(len(motion.names), 2, device=motion.root_p.device,
                                   dtype=motion.root_p.dtype)
        for i, name in enumerate(motion.names):
            if name in cfg.motions:
                self.centers[i] = motion.root_p[motion.clip_id == i, :2].mean(0)

    def __call__(self, S, f, body_positions):
        p, R, _, _, _, _ = S
        c = self.cfg
        clips = self.motion.clip_id[f]
        selected = self.selected[clips]
        distance = (p[..., :2] - self.centers[clips]).norm(dim=-1)
        excess = torch.relu(distance - c.radius)
        # Bounded costs cannot overwhelm all tracking rewards after a fall.
        # expm1 retains precision for small errors near the free disk boundary.
        pos_cost = -torch.expm1(-excess.square() / c.position_std**2)
        penalty = -c.position_weight * pos_cost * CONTROL_DT
        left, right = self.foot_indices
        delta = body_positions[..., left, :] - body_positions[..., right, :]
        spacing = mv3(yaw_mat(R).transpose(-1, -2), delta)[..., 1]
        # Signed left-minus-right separation also discourages crossed feet.
        error = spacing - c.foot_spacing_target
        bonus = c.foot_spacing_weight * torch.exp(-error.square() / c.foot_spacing_std**2) * CONTROL_DT
        return {
            'in_place_selected': selected,
            'in_place_distance_m': torch.where(selected, distance, 0.),
            'in_place_outside': selected & (distance > c.radius),
            'in_place_penalty': torch.where(selected, penalty, 0.),
            'in_place_foot_spacing_m': torch.where(selected, spacing, 0.),
            'in_place_foot_spacing_error_m': torch.where(selected, error.abs(), 0.),
            'in_place_foot_spacing_reward': torch.where(selected, bonus, 0.),
        }


IN_PLACE_SUMS = ('in_place_count', 'in_place_distance_sum', 'in_place_outside_sum', 'in_place_penalty_sum',
                 'in_place_foot_spacing_sum', 'in_place_foot_spacing_error_sum', 'in_place_foot_spacing_reward_sum')
IN_PLACE_LOG_COLUMNS = ('in_place_samples', 'in_place_distance_m', 'in_place_outside_fraction', 'in_place_penalty',
                        'in_place_foot_spacing_m', 'in_place_foot_spacing_error_m', 'in_place_foot_spacing_reward')


def in_place_sums(terms, valid=None):
    # The simulator sanitizes every term with a numeric zero after a physics
    # failure, promoting boolean diagnostics to floating-point 0/1 masks.
    selected = terms['in_place_selected'] > 0
    if valid is not None:
        selected = selected & valid
    return dict(zip(IN_PLACE_SUMS, (
        selected.float().sum(),
        torch.where(selected, terms['in_place_distance_m'], 0.).sum(),
        (selected & (terms['in_place_outside'] > 0)).float().sum(),
        torch.where(selected, terms['in_place_penalty'], 0.).sum(),
        torch.where(selected, terms['in_place_foot_spacing_m'], 0.).sum(),
        torch.where(selected, terms['in_place_foot_spacing_error_m'], 0.).sum(),
        torch.where(selected, terms['in_place_foot_spacing_reward'], 0.).sum(),
    )))
