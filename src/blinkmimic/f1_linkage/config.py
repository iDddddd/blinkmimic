"""Resolved, JSON-serializable explicit F1 actuation checkpoint contract."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

from blinkmimic.f1.f1_constants import ACTION_SCALE, JOINT_NAMES, JOINT_ACTUATOR_PARAMS, LINKAGE_ACTUATOR_GROUPS, REPO


def get_actuation_config() -> dict:
    """Capture parameters and local implementation hashes without external dependencies."""
    sources = [
        "src/blinkmimic/f1/f1_constants.py",
        "src/blinkmimic/f1_linkage/config.py",
        "src/blinkmimic/f1_linkage/core.py",
        "src/blinkmimic/f1_linkage/controller.py",
        "src/blinkmimic/f1_linkage/delay.py",
        "slover/waist_motor_solver.cc", "slover/waist_motor_solver.h",
        "slover/ankle_pitch_solver.cc", "slover/ankle_pitch_solver.h",
    ]
    groups = copy.deepcopy(list(LINKAGE_ACTUATOR_GROUPS))
    linked = {name for group in groups for name in group["joint_names"]}
    upper = [n for n in JOINT_NAMES if any(part in n for part in ("shoulder", "elbow", "wrist"))]
    delay_groups = [
        {"name": "lower_body", "joint_names": [n for n in JOINT_NAMES if n not in linked and n not in upper]},
        {"name": "upper_body", "joint_names": upper},
        *[{"name": g["name"], "joint_names": g["joint_names"]} for g in groups],
    ]
    return {
        "schema_version": 1, "type": "explicit_pd_linkage", "joint_names25": list(JOINT_NAMES),
        "action_scale25": [ACTION_SCALE] * len(JOINT_NAMES),
        "kp25": [JOINT_ACTUATOR_PARAMS[n].kp for n in JOINT_NAMES],
        "kd25": [JOINT_ACTUATOR_PARAMS[n].kd for n in JOINT_NAMES],
        "effort_limits25": [JOINT_ACTUATOR_PARAMS[n].effort_limit for n in JOINT_NAMES],
        "armature25": [JOINT_ACTUATOR_PARAMS[n].armature for n in JOINT_NAMES],
        "groups": groups,
        "ankle_joint_limits": [-.43633, .698131701],
        "physics_dt": .005, "control_dt": .02, "delay_steps": 0,
        "delay_step_range": [0, 4], "delay_groups": delay_groups,
        "jacobian_convention": "J=dq/dmotor; motor_velocity=inv(J)@joint_velocity; joint_torque=inv(J).T@motor_torque",
        "gain_convention": "max(max row absolute sum(inv(J)), max column absolute sum(inv(J))); diagnostic only",
        "source_hashes": {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest()
                          for p in sources},
    }


def actuation_implementation_hashes(config: dict) -> dict:
    """Numeric source locations may change; resolved values are already snapshotted."""
    parameter_sources = {"config.py", "f1_actuator_profiles.json", "f1_constants.py"}
    return {p: h for p, h in config.get("source_hashes", {}).items() if Path(p).name not in parameter_sources}


def actuation_implementation_compatible(saved: dict, current: dict) -> bool:
    """Allow audited playback migrations; training resumes remain exact."""
    old = actuation_implementation_hashes(saved)
    new = actuation_implementation_hashes(current)
    if not old or not new:
        return False
    if old == new:
        return True
    # Gain-cutoff removal and the reset-only 1 mrad interior margin. Online PD,
    # solver geometry and motor limits are unchanged by the latter transition.
    # Solver, delay and all other implementation hashes must still match.
    path = "src/blinkmimic/f1_linkage/controller.py"
    previous = "d079a7f8b1ee6340616f374ad5737166f6829294357fb5e804b308b487f88efc"
    without_cutoff = "208e8657e8bfc6c0adc509dc59ce2ff138dfacd0c683437a9db3d5fd1ea81dce"
    replacement = "0f0bdf9b506a13d873be0cfcc0c08b0c41125898cfe5558b7a2472265dca37fe"
    audited = old.get(path) == without_cutoff or (
        old.get(path) == previous and "max_transmission_gain" in saved)
    if (audited and "max_transmission_gain" not in current
            and new.get(path) == replacement):
        return {**old, path: replacement} == new
    return False


def actuation_action_scale(config: dict) -> list[float]:
    # Legacy F1 snapshots omitted the fixed 0.5 rad/action scale.
    names = config.get("joint_names25", config.get("joint_names", []))
    return config.get("action_scale25", [0.5] * len(names))


def validate_motor_pd_snapshot(saved_args: dict, current: dict | None) -> None:
    """Never replay a motor servo policy on an unverified transmission/model."""
    saved = saved_args.get('actuation')
    if not (saved_args.get('robot') == 'f1_25dof_motor_pd' or
            any((c or {}).get('type') == 'implicit_motor_pd' for c in (saved, current))):
        return
    if (saved_args.get('robot') != 'f1_25dof_motor_pd' or current is None or
            current.get('type') != 'implicit_motor_pd' or saved != current):
        raise ValueError('Closed-chain motor PD checkpoint differs from the requested robot, model or actuator mapping')


def validate_resume_actuation(saved_args: dict, current: dict | None) -> None:
    """A resume must preserve the exact actuator model and resolved parameters."""
    saved = saved_args.get("actuation")
    validate_motor_pd_snapshot(saved_args, current)
    if saved_args.get("robot") in ("f1_25dof_linkage", "f1_linkage") and saved is None:
        raise ValueError("--resume linkage checkpoint is missing its actuation snapshot")
    def resolved(config):
        if config is None:
            return None
        return {**config, "action_scale25": actuation_action_scale(config),
                "source_hashes": actuation_implementation_hashes(config)}
    if resolved(saved) != resolved(current):
        raise ValueError("--resume actuation snapshot differs from this task; refusing cross-type or changed-actuation resume")
