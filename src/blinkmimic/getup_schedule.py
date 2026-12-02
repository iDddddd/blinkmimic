"""Advancement after completed training iterations; counts include original attempts only."""
from dataclasses import asdict, dataclass

CLIPS = ('lie_004_FBX', 'lie_005_FBX')
MOTOR_TORQUE_TASKS = ('f1_25dof_linkage', 'f1_25dof_motor_pd')
PERIOD = 200
ATTEMPTS = 100
EXAM_VERSION = 2
OBJECTIVE_VERSION = 3


def tracking_weight(level):
    return max(2, 10 - level) / 10


def saved_objective(args):
    # Pre-deadline curriculum policies can still be evaluated with their original rewards.
    return dict(getup_legacy_posture=bool(args.get('getup_torque_curriculum')) and
                'objective_version' not in args.get('getup_protocol', {}),
                getup_peak_power_weight=args.get('getup_peak_power_weight', 1.),
                getup_peak_power_threshold_w=args.get('getup_peak_power_threshold_w', 1000.))


@dataclass
class GetupSchedule:
    level: int = 0
    last_check: int = 0
    last_promoted: bool = False
    last_results: dict | None = None

    @property
    def weight(self):
        return (1 + self.level) / 10

    def trained_weight(self, iteration):
        # The policy in the promotion checkpoint was still trained with the old weight.
        return self.level / 10 if self.last_promoted and iteration == self.last_check else self.weight

    def due(self, iteration):
        return iteration == self.last_check + PERIOD

    def finish(self, iteration, results):
        if not self.due(iteration) or set(results) != set(CLIPS):
            raise ValueError('Unexpected get-up exam iteration or incomplete clip set')
        passed = True
        for result in results.values():
            n, alive, stood = (result[k] for k in ('attempts', 'survived', 'stood'))
            if n != ATTEMPTS or not 0 <= stood <= alive <= n:
                raise ValueError('Invalid get-up exam counts')
            passed &= alive >= 95 and stood >= 90
        self.last_check, self.last_results, self.last_promoted = iteration, results, passed
        self.level += int(passed)
        return passed

    def snapshot(self):
        return {**asdict(self), 'next_weight': self.weight}

    @classmethod
    def restore(cls, saved, iteration):
        if not saved:
            raise ValueError('Missing get-up curriculum checkpoint state')
        fields = dict(saved)
        weight = fields.pop('next_weight')
        schedule = cls(**fields)
        if (schedule.last_check != iteration // PERIOD * PERIOD or schedule.weight != weight or
                not 0 <= schedule.level <= iteration // PERIOD):
            raise ValueError('Get-up curriculum state disagrees with checkpoint iteration or weight')
        return schedule


def restore_eval_weight(mdp, ck):
    """Set the objective for the saved policy, including when evaluating a watched run."""
    if bool(ck['args'].get('getup_torque_curriculum')) != (mdp.getup is not None):
        raise ValueError('Get-up curriculum differs from evaluation configuration')
    if mdp.getup is not None:
        s = GetupSchedule.restore(ck.get('getup_schedule'), ck['iteration'])
        if saved_objective(ck['args']) != {k: getattr(mdp.cfg, k) for k in saved_objective(ck['args'])}:
            raise ValueError('Get-up objective differs from evaluation configuration')
        mdp.getup.set_level(s.level - int(s.last_promoted and s.last_check == ck['iteration']))
