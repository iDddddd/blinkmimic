> Superseded: the user rejected this experiment on 2026-11-05. Its result and optimized-motion directories were deleted. Use the standup-recalibration plan and docs/standup_reference_refinement.md instead.

# Contact-aware reference refinement

User scope: original calibrated chairs, allow pose/timing changes, preserve stand–sit–stand. Produce independent 50 Hz references; preserve originals and training/controller implementation.

Approach: deterministic native MuJoCo rollouts under saved learned tracker, with bounded time scaling and smooth low-dimensional joint-target adjustments. Optimize measured full-body motor squared effort with extra weights on both knees, ankle pitch and waist motors. Compare against same tracker's unmodified-reference rollout, not unsupported raw inverse-dynamics torques. No floating-base actuator or external support. Warm up frame zero until feet settle before recording. Export physically executed states, reference guide and 200 Hz torque diagnostics separately. This is local simulation-based refinement, not globally optimal direct collocation; exported references require training/validation in their own right.

- [x] Unit test time reparameterization and effort calculation; run actual packaging acceptance checks.
- [x] Implement reproducible offline search and independent export with source hashes.
- [x] Measure four nominal-chair baselines and search candidates using actual motor torques/contacts.
- [x] Accept only finite, complete, seated-contact, standing-recovery candidates with objective reduction; report all phase and peak tradeoffs.
- [x] Load resulting NPZ through training loader; verify playback, joint/linkage ranges and contacts; render comparison previews.
- [x] Write report with validated scope and remaining limits.

Final artifacts: `data/motions/sit_f1_dynamics_opt/` (4 clips + chairs.json),
`results/f1_reference_dynamics_20261105/final/report.md`, validation JSON,
200 Hz dynamics arrays, four motor torque plots and four paired preview videos.
Three unit tests pass; scripts compile; git diff whitespace check passes.
All four native old-policy replays complete one loop with finite state and no linkage fault.
These are basic playback checks, not a measured savings claim for retrained or unchanged-policy tracking.

Final full-body phase-weighted squared torque reductions: 50.2%, 42.2%, 31.1%, 20.2%.
002/005 original-reference tracker baselines fail seating criteria; savings include restored seat support.
005 initial stance shifts +0.105696 m along nominal chair heading and maximum foot displacement is 0.249 m.
006 seated body torque squared rises 24.1%; final candidates retain torque peaks and compliant penetrations
up to 7.19 mm at physics sampling. No claim that all joints or phases improve.
Source motion hashes match embedded provenance; nominal chair pose checked directly against native simulation
for all four clips (deployment's retained training randomization range fields are inactive in native playback).
New GPU training has not been started.
