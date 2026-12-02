# F1 linkage randomization implementation plan

**Goal:** Add the user's requested training randomization to `f1_25dof_linkage`.

**Architecture:** Extend the existing domain-randomization configuration and context; add a physics-rate grouped command FIFO to the linkage controller. Keep masked resets, pushes, and sampling capturable, and include the new context in world-model mirroring and checkpoint metadata.

**Tech stack:** Python, PyTorch, MuJoCo, mjlab/MuJoCo Warp, unittest.

**Specification:** User request in this thread, including the preceding ranges and five delay groups.

## Constraints

- Per-body independent uniform mass/inertia scale [0.8, 1.2], sampled at startup.
- Per-joint independent zero offset [-0.05, 0.05] rad, sampled at startup.
- Independent per-reset joint Coulomb friction [0, 0.2] Nm and viscous friction [0, 0.02] Nm s/rad.
- Root velocity kicks every 1–3 s: linear half-ranges (0.5, 0.5, 0.2), world angular (0.52, 0.52, 0.78).
- Per-reset integer command delay [0, 4] physics steps, independently per environment and group. Five groups: direct lower body (including waist yaw), direct upper body, coupled waist, left ankle pitch, right ankle pitch. Feedback remains current.
- Training randomization only; nominal evaluation/native playback has zero delay and no new randomization.
- Preserve ordinary F1 and G1 configuration and existing workspace edits.

## Tasks

- [x] Add behavioral tests in `tests/test_f1_randomization.py`: startup values survive both reset paths; reset friction changes only selected environments; delayed command impulses arrive on the requested substep while feedback changes immediately; left/right context mirrors correctly; pushes respect bounds and mask; CUDA Graph replay follows changed masks.
- [x] Add `f1_linkage/delay.py`, integrate controller reset/compute, configure groups and expose `RobotSpec.has_action_delay` so the world model receives the previous policy action. Seed the FIFO with the zero-action target after environment reset.
- [x] Extend `dr.py` with startup mass/offset and reset absolute friction values; scale mass and inertia together and recompute constants. Write measured parameters and delay steps to `xi`.
- [x] Extend `mirror.py` with body/joint/group permutations; update `env.py` push/reset paths to fixed-size device operations and remove obsolete training graph restrictions.
- [x] Preserve nominal native export, record randomization configuration in training args, document lifecycle/ranges in README.
- [x] Run new tests first to observe failure, then CPU/GPU integration and existing F1/G1 compatibility tests; run a small training invocation with the main graph/mirror/contact/failure-sampling paths enabled.

## Verification commands

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m unittest tests.test_f1_randomization -v
OMP_NUM_THREADS=4 .venv/bin/python -m unittest tests.test_f1_linkage_core tests.test_f1_linkage_env tests.test_f1 tests.test_robot_compat
```

Training smoke parameters: 16 environments, tiny networks/batches, a temporary motion fixture and temporary log directory, `--wm_mirror 0.5 --wm_structured --fail_reset 0.3 --contact_reward 0.25 --bin_fix --cuda_graph --graph_early --collect_graph --reset_masked` with prerequisites. Verify finite updates, sampled context and successful collection graph replay.

## Verification results

- Initial command-delay/context tests failed before implementation, then passed.
- CPU MuJoCo oracle exposed shared derived mass constants and shared `stat.meaninertia`; both were expanded per environment and independently verified.
- 31 randomization/F1/G1 compatibility tests passed before review refinements; after refinements, all 21 randomization/environment/motion-I/O tests passed (including the new physical-friction test).
- Export/playback suite: 21 tests, one preexisting G1 asset-dependent skip. Added saved-DR provenance regression failed before its fix and passed afterward.
- Final smoke run: seed 42, 16 environments, 8 updates, structured world model, mirror augmentation, contact reward, failure sampling, compiled MDP, CUDA Graph collection/reset and network updates. Exit 0; finite world-model, policy and critic checkpoint tensors.
- Actual linkage smoke checkpoint exported successfully; ONNX/PyTorch maximum difference 5.96e-08. Native simulation loaded it with zero delay and saved training-randomization metadata.
- Read-only review findings addressed. No full-scale convergence run was performed.

Temporary verification artifacts: `/tmp/f1_dr_final_regression.log`, `/tmp/f1_dr_training_smoke_final.log`, `/tmp/blinkmimic_f1_dr_smoke_final`, `/tmp/f1_dr_real_export.log`.
