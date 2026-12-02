# Forward randomized training implementation plan

**Goal:** Retrain walk_forward_035 with F1 physical, reset and observation randomization, including 0–4 physics-step command delay.

**Architecture:** Add an isolated f1_forward_rand RobotSpec sharing the nominal XML, implicit PD, rewards and unchanged Actor. Apply grouped target delays before each physics step; expose delay and other random parameters only to the world model and critic. Preserve the nominal task and checkpoint.

**Approved scope:** Startup mass 0.8–1.2, friction 0.3–1.2, CoM x ±0.025/y,z ±0.05 m, joint offset ±0.05 rad fixed at startup. Reset Coulomb 0–0.2 Nm and viscous 0–0.02 Nm s/rad, default F1 reset perturbations. Root pushes every 1–3 s; five independently sampled delay groups 0–4 steps per reset. Default SensingCfg observation noise. Same PD, reward, input dimensions and single reference as nominal.

- [x] Add failing CPU configuration/context/mirror tests and GPU reset/delay/graph integration test.
- [x] Add separate implicit command-delay contract and randomized profile, generalize shared forward-tracking branches, snapshot resume contract and nominal playback support.
- [x] Verify CPU regressions and GPU integration, inspect independently, run short smoke.
- [x] Train from scratch for 6000 updates, monitor logs and evaluate nominal and randomized performance; report checkpoint and play command.

Training: 1024 environments, seed 42, WM/pi batch 1024, replay 500 steps, timestamped logs under logs/f1_forward_rand, SwanLab enabled.
