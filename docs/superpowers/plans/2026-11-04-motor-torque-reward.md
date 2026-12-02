# Motor torque reward implementation plan

**Goal:** Reduce applied motor torque in both F1 ankle motors and both waist motors.

**Architecture:** Measure the mean squared motor-limit-normalized applied torque over four motors and four physical substeps. Add a negative dt-scaled term to real rewards. An optional small supervised cost head in the world model learns this measured transition cost; imagined policy returns use its differentiable prediction at the pre-transition state/action. Actor observations and actuator implementation remain unchanged.

**Tech stack:** PyTorch, MuJoCo Warp, existing CUDA graph training.

**Constraints:** Weight is nonnegative, opt-in CLI default 0; recommendation 0.1. Checkpoint args persist weight; reject resume with a different objective. Cost is a symmetric scalar under mirroring. Default/legacy state dicts remain unchanged. No controller file edits (deployment source hashes). Evaluation restores reward weight from checkpoint. Keep actual-vs-predicted distinction explicit.

- [x] Test normalized applied torque and four-substep averaging; implement helper and simulator reward.
- [x] Test replay labels and differentiable cost-head fitting; implement optional replay/model paths.
- [x] Connect CLI, model loss, imagined return, persistence and diagnostics.
- [x] Verify disabled behavior, gradients, CUDA graphs, resume, full suite and low-memory training path.
- [x] Review implementation and document formula, command and limitations.

Validation: full suite 84 tests (1 skipped), then 6 focused tests including two additional validation/resume-metadata regressions. Eight-environment CUDA Graph training and same-objective resume passed. Full-size 2048-environment/1024-batch/500-step-buffer training completed 8 iterations, all saved model tensors finite; sampled whole-device peak 11204 MiB. Independent review's metadata ordering and masked MSE diagnostics findings resolved. Short runs validate execution, not long-run torque reduction.
