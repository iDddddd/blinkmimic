# BlinkMimic

**Whole-body motion tracking for the Unitree G1 in about 3 minutes on one RTX 4090.**

BlinkMimic trains one policy for all 40 LAFAN1 clips (2.45 h of motion) to an evaluation normalized return of 0.82
in **2.9 min of training on one RTX 4090** (mean of 3 seeds), and to 0.82 with 0 of 40 clips failed for 3
checkpoints in a row in **3.4 min**.

Like SuperMimic and InstantTrack, BlinkMimic learns one differentiable world model and trains the policy by backpropagation through
imagined rollouts, on [mjlab](https://github.com/mujocolab/mjlab) / MuJoCo Warp. BlinkMimic changes how the policy
is optimized and where the simulator spends its resets ([details](#what-blinkmimic-changes)).

![Equal training time (3.1 min). SuperMimic and InstantTrack v1.2 fall on fallAndGetUp1_subject1; BlinkMimic tracks it.](docs/static/hero.gif)

*Each policy after 3.1 min of training (seed 0), on `fallAndGetUp1_subject1`: the first 8 s, then 30–42 s,
simulated in MuJoCo Warp under evaluation conditions. Blue ghost: reference motion. A faded panel has fallen.*

## Results

All runs on one RTX 4090 (driver 580, CUDA 12.8, torch 2.9.0), the GPU otherwise idle. 40 LAFAN1 clips; every
checkpoint (one per 100 iterations) evaluated on all 40 clips from their first frame with 4 replicas; return and
failed clips are averaged over the replicas. Minutes are training wall-clock, including compilation, CUDA-graph capture, probe sweeps and
checkpointing, excluding process start-up and data loading.

![Training time to return ≥ 0.82 (left) and to the strict target (right)](docs/static/time_to_target.svg)

### Time to target

| | seeds | first return ≥ 0.82 (min) | ≥ 0.82 and 0 failed, 3 checkpoints in a row (min) | iterations to first ≥ 0.82 | ms / iteration |
|---|---|---|---|---|---|
| SuperMimic | (1) | ≈ 41 (estimated) | ≈ 86 (estimated) | 7898 | 310 |
| SuperMimic + EMA | (3) | ≈ 30 (estimated) | ≈ 32 (estimated) | 5749 / 6000 / 5856 | 310 |
| InstantTrack v1.2 | 3 | 5.59 / 6.31 / 5.78 (**5.89**) | 7.29 / 8.52 / 6.28 (**7.36**) | 2500 / 2800 / 2500 | 141 |
| **BlinkMimic** | 3 | 2.89 / 3.28 / 2.64 (**2.94**) | 3.32 / 3.28 / 3.53 (**3.38**) | 1300 / 1500 / 1200 | 133 |

"First return ≥ 0.82" is SuperMimic's metric, the strict column InstantTrack's. ms / iteration = training
wall-clock / iterations.
SuperMimic times are estimated: the iterations at which InstantTrack's SuperMimic runs reach the target (strict:
16665; 5749 / 6000 / 6971) × 310 ms per iteration, measured for SuperMimic on our RTX 4090.

BlinkMimic is 6% cheaper per iteration than InstantTrack v1.2 and needs about half the iterations.

With 6 checkpoints in a row instead of 3, BlinkMimic reaches the target in 2 of 3 seeds (5.36, 3.53 min) and
InstantTrack v1.2 in 1 of 3 within 4500 iterations.

### Equal training time

Mean return / failed clips (of 40) at the last checkpoint within the budget. These SuperMimic runs took 331–348 ms
per iteration (310 ms above).

| training time | SuperMimic (1 seed) | SuperMimic + EMA (3 seeds) | InstantTrack v1.2 (3 seeds) | **BlinkMimic** (3 seeds) |
|---|---|---|---|---|
| 3.1 min | 0.179 / 29.2 | 0.002 / 40 | 0.639 / 12.3 | **0.821 / 1.5** |
| 4.5 min | 0.367 / 16.8 | 0.231 / 28.9 | 0.767 / 5.0 | **0.851 / 0** |
| 7.8 min | 0.495 / 12.2 | 0.480 / 14.0 | 0.846 / 0.1 | **0.861 / 0** |

![Return and failed clips over training time](docs/static/curves.svg)

### Tracking quality at equal training time

Mean of 3 seeds, one deterministic rollout per clip (`tools/eval_metrics.py`), at iteration 2000 (4.3–4.6 min) and at
the last checkpoint within 7.8 min (v1.2: iteration 3400; BlinkMimic: 3500).

| training time | method | return ↑ | failed clips ↓ | body pos (cm) ↓ | body ori (°) ↓ | joints (°) ↓ | foot slip (cm/s) ↓ | contact agreement ↑ | penetration (mm) ↓ |
|---|---|---|---|---|---|---|---|---|---|
| 4.4 min | InstantTrack v1.2 | 0.765 | 5.3 | 5.15 | 10.3 | 4.85 | 7.75 | 0.746 | 0.079 |
| 4.4 min | **BlinkMimic** | **0.851** | **0.3** | **3.74** | **7.37** | **3.99** | **6.87** | **0.757** | **0.061** |
| 7.8 min | InstantTrack v1.2 | 0.847 | 0 | 4.07 | 8.29 | 4.77 | 7.18 | **0.775** | 0.061 |
| 7.8 min | **BlinkMimic** | **0.862** | 0 | **3.44** | **7.02** | **4.19** | **6.66** | 0.765 | **0.058** |

Foot slip of the reference motion itself: 10.2 cm/s.

## What BlinkMimic changes

| | SuperMimic ([supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)) | InstantTrack v1.2 | BlinkMimic | flag |
|---|---|---|---|---|
| policy EMA, resets before recent failure points, contact reward, world model 3 × 1024, learning rate 4e-4 | – | ✓ | ✓ | `PRESET[instanttrack]` |
| no host synchronization in the update loop, fused Adam, fused rotations, more of the step compiled | – | ✓ | ✓ | |
| Muon on the hidden weight matrices of policy and world model (Jordan et al. 2024; Liu et al. 2025) | – | ✓ | ✓ | `--pi_opt muon --wm_opt muon` |
| world-model and policy updates as CUDA graphs | – | ✓ | ✓ | `--cuda_graph` |
| goal encoding batched before each imagined rollout (same result, fewer kernels) | – | ✓ | – | |
| action built on the reference pose | – | ✓ | ✓ | `--pi_ref_skip` |
| policy encoder / decoder | 2048-1024-512-256 | 1024-512-256 | 2048-1024-512-256 | `--enc_hidden --dec_hidden` |
| world-model-only warm-up | 500 iterations | 500 iterations | none | `--wm_only_iters 0` |
| semi-implicit world model: predicts velocity increments and integrates positions | – | – | ✓ | `--wm_structured` |
| left-right mirror augmentation of half of each world-model batch | – | – | ✓ | `--wm_mirror 0.5` |
| reset-statistics fixes (duplicate bins; per-clip contact floor of the contact reward) | – | – | ✓ | `--bin_fix --ref_contact_fix` |
| evaluation-guided resets: from iteration 1000, every 125 iterations the deployed policy is swept over all clips under evaluation conditions; 15% of the resets go to the 10 s before the places where it fails | – | – | ✓ | `--eprobe_*` |
| imagined-rollout batch (policy and critic) | 4096 | 4096 | 2048, policy learning rate 4×, decayed to 1× over 300 iterations once the training return reaches 0.75 (by iteration 1400) | `--pi_batch --pi_lr_mult --lr_decay_*` |
| collection step, episode resets and probe sweep as CUDA graphs; sweep on a side stream; checkpoints written by a background thread | – | – | ✓ | `--graph_early --collect_graph --reset_masked --eprobe_graph --eprobe_async --ckpt_light` |

The released recipe is `PRESET[main]` in [`scripts/presets.sh`](scripts/presets.sh). `python -m blinkmimic.train`
without flags is the SuperMimic baseline; all methods share simulator, MDP, reward and evaluator.

## Setup

Linux x86_64, an NVIDIA GPU with a driver for CUDA 12.8, [uv](https://docs.astral.sh/uv/), `git`, `curl`, `python3`
(and `ffmpeg` for videos).

```bash
git clone https://github.com/fuyichen0725/blinkmimic.git
cd blinkmimic
uv sync                          # .venv with mjlab, MuJoCo Warp, Warp, torch 2.9.0 (CUDA 12.8)
tools/download_data.sh           # 40 G1-retargeted LAFAN1 clips + G1 description -> data/
uv run python tools/test_env.py  # sanity check: FK vs simulator, state round-trip, reference playback
```

## Train, evaluate, reproduce

> **Train on an otherwise idle GPU.** On a shared GPU, `--eprobe_async` can crash with an illegal memory access;
> add `--eprobe_async 0` there.

```bash
bash scripts/train.sh logs/run_s0 --seed 0          # 6000 iterations, a policy checkpoint every 100
uv run python tools/eval_batch.py --run_dir logs/run_s0 --group 18 --reps 4   # 18 checkpoints per batch
uv run python tools/time_to_target.py logs/run_s0
bash scripts/reproduce.sh logs/reproduce             # the table above: 3 seeds, evaluation, time to target
```

Other tools: `tools/eval_metrics.py` (accuracy and contact metrics), `tools/render.py` (videos from
`python -m blinkmimic.evaluate --record`), `tools/export_onnx.py` and `tools/play_onnx.py` (deployment format and a
check of it in the simulator; `play_onnx.py` needs `onnxruntime`: `uv run --with onnxruntime python tools/play_onnx.py ...`).

### SwanLab tracking

Training uploads metrics and configuration to the **`blinkmimic`** SwanLab project by default,
using the logged-in user's workspace. Run `uv run swanlab login` once on a new machine.
Each timestamped training directory gets its own experiment, named `task/timestamp`;
its cloud URL and ID are saved in `swanlab_run.json`. Training records CSV metrics,
probe success rates (at the iteration where async results are applied), the XML SHA256,
and the actual joint position limits. CSV files and checkpoints remain in the run directory.

Use `--swanlab_project NAME`, `--swanlab_workspace NAME`, or `--swanlab_name NAME` to customize
the destination. `SWANLAB_PROJECT`, `SWANLAB_WORKSPACE`, and `SWANLAB_MODE` also supply defaults.
Use `--swanlab_mode offline` to record locally or `--no_swanlab` to disable tracking.
Online connection failures fall back to offline logging; if initialization cannot complete,
CSV and `swanlab_metrics.jsonl` still preserve the metrics without interrupting training.
Offline SwanLab directories can later be uploaded with `uv run swanlab sync <run_dir>/swanlab`.

Existing runs can be imported without rerunning training:

```bash
PYTHONPATH=src .venv/bin/python tools/upload_swanlab.py \
  logs/f1_nosit/20261106_175018 \
  logs/f1_nosit_waist_limits/20261106_204018
```

The importer uses the saved `args.json`, every finite CSV scalar, and probe results from
`stdout.log`, preserving iteration numbers. Reimporting unchanged files does not create
duplicate experiments. If the original XML is available, add `--model_xml PATH` to record
its historical joint limits; never substitute a newer XML for an older run.
Imported runs omit hardware monitoring of the import process, since it is not the original training.

### F1 25-DoF

`scripts/train.sh <task_dir>` creates a new `YYYYmmdd_HHMMSS` subdirectory in
Asia/Shanghai time on every invocation, including `--resume`. Same-second
collisions get `_1`, `_2`, etc. The printed directory contains `stdout.log`,
`args.json`, and checkpoints; use that full path for playback and evaluation.
Existing files in the task directory are preserved. Direct invocations of
`python -m blinkmimic.train --log_dir ...` still use the exact directory supplied.

`--robot f1_25dof` (alias `f1`) uses
`data/robots/f1_description/mjcf/f1_simple_collision_25dof.xml` and the 40 retargeted clips in
`data/motions/lafan1_f1`. The CSV manifest defines the 25-joint order: root xyz, quaternion xyzw,
then 25 joint angles at 30 Hz, resampled to 50 Hz for training.

`src/blinkmimic/f1/f1_constants.py` is the central parameter source: `JOINT_ACTUATOR_PARAMS`
sets each joint's `kp`, `kd`, torque/speed limits and armature; `ACTION_SCALE` is
**0.5 rad/action**. The previous `robolab_h_pd` values are preserved without reading
`f1_actuator_profiles.json`.
Default joint positions are zero, matching the profile's source configuration. The original
robot geometry, fixed links and self-collisions are retained; mjlab supplies the ground and
replaces the XML torque motors with exactly 25 position actuators. Profile velocity limits are
stored as joint metadata; MuJoCo implicit PD does not impose hard joint speed limits.
The contact reward uses F1's ankle-roll bodies, a 6.65 cm origin-height threshold (5.15 cm foot
support height plus 1.5 cm margin), and the preset's per-clip reference contact calibration.
Mirror augmentation uses F1's actual arm axes: shoulder yaw retains sign and elbows reverse sign.

Run the default 6000-iteration recipe directly with the repository Python (no `uv run` needed):

```bash
PYTHON="$PWD/.venv/bin/python" bash scripts/train.sh logs/f1_25dof_robolab_h_pd_s0 \
  --robot f1_25dof --motion_dir data/motions/lafan1_f1 --seed 0 --eprobe_async 0
```

For an existing Conda environment with PyTorch 2.7, use Adam for both networks because this
version has no `torch.optim.Muon`. This changes the optimizer from the released recipe;
the F1 model, actuator profile and reference motions are the same:

```bash
conda activate mjlab
PYTHON=python bash scripts/train.sh logs/f1_25dof_robolab_h_pd_adam_s0 \
  --robot f1_25dof --motion_dir data/motions/lafan1_f1 --seed 0 \
  --pi_opt adam --wm_opt adam --eprobe_async 0
```

Both commands use the main preset's 4096 environments and save checkpoints every 100 iterations.
On a GPU shared with other jobs, reduce memory with `--num_envs 1024` (this changes the training
batch of simulator transitions). `--eprobe_async 0` runs probe sweeps synchronously.
Training quality and convergence time for F1 have not been established by the G1 benchmarks above.

F1 also accepts named motion NPZs alongside CSVs. Convert GMR PKLs using:

```bash
PYTHONPATH=src python tools/convert_f1_pkl_to_npz.py \
  --input_dir data/motions/seed_f1_pkl --output_dir data/motions/seed_f1_npz
```

The converter maps `dof_names` to the 25 active joints by name. Training arrays are `root_pos`,
`root_quat` (wxyz), `joint_pos`, `joint_names`, and scalar `fps`, with `schema_version=1` and
`quaternion_order="wxyz"`. Original 32-joint angles/names remain in `source_joint_pos` and
`source_joint_names`; source metadata and conversion details are stored as a JSON string.
No object arrays or pickle are required when loading an NPZ. Conversion preserves the input
frame rate (these SEED clips are about 120 Hz); the training motion library resamples to 50 Hz.

GMR PKL `root_rot` defaults to xyzw; use `--quat_order wxyz` for a source that explicitly uses
scalar-first quaternions. Active angles are clipped to the training model's limits, with changes
reported in `manifest.json`; `--no_clip_joint_limits` keeps the original active angles instead.
The extra scapula, wrist and neck joint motion is retained as source data, while training uses
the 25-DoF model with these joints fixed. This is a projection onto active joints, not a new IK retarget.

Train on the converted files by changing `--motion_dir` to `data/motions/seed_f1_npz` and using
a new log directory, for example `logs/f1_25dof_seed_adam_s0`. Existing LAFAN1 defaults stay the same.
For native playback/export, pass the full NPZ path to `--motion`. The export configuration records
its path and checksum; playback loads and processes the original reference in memory.

For the physical closed-chain F1 with MuJoCo position servos on all 25 motor shafts, see [motor-space PD training, playback, and get-up curriculum](docs/f1_motor_pd.md).

### F1 explicit PD with waist and ankle linkages

`f1_25dof_linkage` is an independent training variant of `f1_25dof`. It keeps the
25-DoF model, observation/action order, SEED motions and `robolab_h_pd` parameters,
and computes PD torques explicitly at every 5 ms physics step. Policy updates remain
at 50 Hz. Start a fresh single-seed run in Conda with:

```bash
conda activate mjlab
PYTHON=python OMP_NUM_THREADS=4 bash scripts/train.sh \
  logs/f1_25dof_seed_explicit_linkage_adam_s0 \
  --robot f1_25dof_linkage \
  --motion_dir data/motions/seed_f1_npz \
  --seed 0 --num_envs 1024 --iterations 3500 \
  --pi_opt adam --wm_opt adam --eprobe_async 0
```

The waist pitch/roll transmission has two hardware motors; each ankle pitch has
one. Their geometry and coordinate conventions come from `slover/`. The policy
still commands virtual joint positions. The controller converts these to motor
positions and applies **fixed motor-space PD gains**, then maps motor torque back
to joint torque using the actual-state Jacobian:

```text
J = d(joint position) / d(motor position)
motor_velocity = inverse(J) @ joint_velocity
motor_torque = Kp * (motor_target - motor_position) - Kd * motor_velocity
joint_torque = inverse(J).T @ limited_motor_torque
```

| Motor group | Kp | Kd | Torque limit (Nm) | Speed limit (rad/s) |
| --- | ---: | ---: | ---: | ---: |
| Waist left/right (each) | 40 | 1.5 | 15 | 9.42 |
| Ankle pitch left/right (each) | 40 | 1.5 | 36 | 16.5 |

Edit `LINKAGE_ACTUATOR_GROUPS` in the same `f1_constants.py` for these motor-space
gains and limits. The four linked joints use these values in place of their
joint-space PD entries; changing only `JOINT_ACTUATOR_PARAMS` does not change their motor PD.

Motor torque is clipped before transmission mapping. Above the speed limit,
propulsive torque is removed and braking torque is retained. The other 21 joints
use their original profile gains and torque limits with explicit joint-space PD.
Joint-side armature is preserved; this is an equivalent transmission model
without additional rigid linkage bodies. Training uses the randomization below.

For `--robot f1_25dof_linkage`, `--motor_torque_weight 0.1` alone keeps the original
four-motor objective. Add `--motor_torque_scope full_body` to apply the base weight
to the mean squared normalized torque of **all 25 motors** (21 direct, 2 waist
motors, 2 ankle pitch motors). Optional **additive** weights in this scope:

| Flag (default `0`) | Squared normalized torque measured on each physics step |
| --- | --- |
| `--waist_pitch_torque_weight` | Mapped waist pitch **joint** torque / nominal pitch effort scale (currently 15 Nm) |
| `--waist_roll_torque_weight` | Mapped waist roll **joint** torque / nominal roll effort scale (currently 10 Nm) |
| `--ankle_pitch_torque_weight` | Mean squared fraction of physical motor torque limit over left and right ankle pitch |

Waist scales come from the controller snapshot and do not clamp mapped joint torque.
For example, append `--motor_torque_scope full_body --motor_torque_weight 0.1
--waist_pitch_torque_weight 0.01 --waist_roll_torque_weight 0.02
--ankle_pitch_torque_weight 0.01` on one line to a fresh training command.
Zero additional weights leave only the base penalty. Individual weights also work
with zero base weight. The reward subtracts the weighted sum of costs averaged
over the physics substeps, times the control timestep. Outside the get-up curriculum, the scalar `motor_effort`
in replay/logs is that weighted sum divided by the sum of active weights; the
same multiplier restores the reward in imagination. Compare raw torque traces
when comparing experiments with different weights. Start a new run when changing
scope or weights; evaluation restores them from the checkpoint.

**F1 lying get-up curriculum.** Train both references with the following command. The
curriculum flag selects `full_body` and an initial base weight of `0.1` by default.

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_lie_curriculum \
  --robot f1_25dof_linkage --motion_dir data/motions/lie_f1 \
  --getup_torque_curriculum --motor_torque_scope full_body --motor_torque_weight 0.1 \
  --num_envs 2048 --seed 42 --iterations 6000 \
  --wm_batch 1024 --pi_batch 1024 --buffer_steps 500 --eprobe_async 0
```

The get-up windows use absolute time in the full references: 16–23 s for
`lie_004_FBX`, 13–22 s for `lie_005_FBX`. Only at the deadline (23 s or 22 s),
award one point if the pelvis height is within ±8 cm of that clip's final-second
median. Earlier height or uprightness earns no separate bonus. The forward score
is binary; imagined policy updates use a smooth height gradient outside the band.
Middle-window imitation and reference-contact tracking start at 100%, lose **10
percentage points per promotion**, and stop at 20%. The edges blend over 0.5 s;
outside the window tracking stays at 100%. As before, reference height and tilt
termination relax in the middle, and actuator limits and fault guards stay active.

Each 20 ms control step also incurs a soft peak-power cost. At each physics
substep, sum positive mechanical power `max(torque * speed, 0)` over all 25 motors,
using motor-side signals for the linkages. Take the largest of the four sums.
The penalty is `-0.02 * weight * max(peak_W / threshold_W - 1, 0)^2`;
`--getup_peak_power_threshold_w` defaults to `1000`, `--getup_peak_power_weight`
to `1` (`0` disables the penalty). This is mechanical output, not battery power.

Every 200 completed iterations, the deployable policy is tested in physics on the
same seeded set of 100 randomized worlds per clip, from 15 s and 12 s respectively.
Each clip must independently have **at least 95 survivors and at least 90 standing
successes out of the original 100 trials**. A survivor counts as standing if its
pelvis height is within ±8 cm (inclusive) of the reference clip's median pelvis
height over the final second at **every one of the final 50 control steps**.
Tilt, speed, foot loading and other ground contacts are not standing criteria.
`imag_survival` is a training diagnostic and does not enter this decision.

A pass raises the full-body torque coefficient by 0.1 and lowers middle tracking
**starting next iteration**; a failure holds both. Torque has no cap.
In this mode `motor_effort` in `train_log.csv` is the measured **unweighted**
25-motor mean squared normalized torque. `getup_tracking_weight` records the middle
tracking fraction; `mean_step_peak_power_kw` averages the measured per-step peaks over
worlds and logged steps (it is not the maximum of a whole replay). The detailed exam counts, reasons and
old/new weights are in `getup_exams.jsonl`. Use the same command and append
`--resume <run>/last.pt` to resume a curriculum run (including the same seed and
optional axis weights, peak-power settings and exam protocol). Historical posture-reward
checkpoints can still be evaluated with their own rewards; start a new run for the
deadline objective, which has an additional world-model power output. A full resumable checkpoint is saved at each exam. Existing
non-curriculum checkpoints still play normally but are not curriculum resumes. To score a saved
policy independently under these same standing criteria, run:

```bash
PYTHONPATH=src .venv/bin/python -m blinkmimic.getup_exam \
  logs/f1_lie/20261123_143824/ckpt_003000.pt \
  --motion_dir data/motions/lie_f1 --seed 42 --output /tmp/getup_exam.json
```

| Linkage training randomization | Range | Sampling lifetime |
| --- | --- | --- |
| Body mass and inertia | Independent uniform scale `[0.8, 1.2]` for every robot body, including the torso; inertia scales with mass and derived constants are recomputed | Startup, fixed across resets |
| Joint zero offset | Independent `[-0.05, 0.05]` rad for all 25 controlled joints | Startup, fixed across resets |
| Joint Coulomb friction | Independent `[0, 0.2]` Nm, using MuJoCo `dof_frictionloss` | Every episode reset |
| Joint viscous friction | Independent `[0, 0.02]` Nm s/rad, using `dof_damping`; separate samples from Coulomb friction | Every episode reset |
| Root velocity kicks | World linear half-ranges `(0.5, 0.5, 0.2)` m/s; world angular half-ranges `(0.52, 0.52, 0.78)` rad/s | Independent timer per world, uniform 1–3 s; timer restarts on reset |
| Command delay | Uniform integer `{0,1,2,3,4}` physics steps (0–20 ms), independent per environment and group | Every episode reset |

The five delay groups are direct lower-body joints (including waist yaw), direct
upper-body joints, coupled waist pitch/roll, left ankle pitch, and right ankle
pitch. Each group shares one lag. The FIFO delays virtual joint-position commands
before linkage conversion; PD feedback always uses the current physical state.
At reset its history holds the zero-action target, including the sampled offset.
The offset is subtracted from joint observations and added to the nominal PD
target; the reference reset pose itself is not shifted by the encoder offset.
MuJoCo uses one joint friction-loss value for Coulomb friction, rather than
independent static and dynamic joint friction coefficients.

The existing contact friction and torso CoM randomization remain enabled. New
mass, friction and delay parameters are included in the world-model/critic
context and mirrored with the corresponding bodies, joints and delay groups.
The world model also receives the previous policy action to represent the delay.
Ordinary resets, masked resets and CUDA Graph collection support these terms.
Evaluation with randomization disabled and native sim2sim use nominal parameters
and zero command delay. This configuration applies to `f1_25dof_linkage` only;
start a new training run because the model context and actuator snapshot changed.

Command projection follows the waist solver's reachable workspace and the ankle
motor stops (-24 to +39 degrees), intersected with the virtual joint limits.
Actual feedback is never projected. Non-finite, geometrically invalid, or truly
singular feedback latches a transmission fault and removes that group's torque.
The inverse-Jacobian row/column absolute-sum gain remains a diagnostic metric and
is no longer an independent deployment cutoff, matching the native solver.
Training terminates the episode for an actual solver fault; native playback
reports that fault and stops. Both ordinary and masked resets initialize the
linkage branch from the reachable reset pose and clear fault state. Repeating a
reference clip preserves the controller and physics state.

Legacy checkpoints from the known gain-limited controller can still be exported
and played with the gain cutoff removed; other controller/solver source changes
remain checked. This does not alter the checkpoint file. Resuming training still
requires the same actuation snapshot: start a new run for this changed controller.

Checkpoint training arguments include `domain_randomization` and an `actuation`
snapshot with gains, limits, delay groups/range, transmission conventions and
solver source hashes. Native playback uses
the same control kernel at each physics substep. New exports still contain only
`policy.onnx` and `deploy.json` per checkpoint, and accept `--bundle --motion` as
described below. The original implicit-PD `f1_25dof` task remains available.

### Native MuJoCo sim2sim and deployment export

Open an interactive native MuJoCo viewer with the trained policy running through ONNX Runtime on the CPU:

```bash
OMP_NUM_THREADS=4 uv run --with onnxruntime python tools/sim2sim.py \
  --ckpt logs/repro_20261103_s0/ckpt_003500.pt --motion dance1_subject1
```

Conda works too. In an environment that already has PyTorch, mjlab and MuJoCo, install
`onnx` and `onnxruntime` if missing, then run from the repository root:

```bash
conda activate mjlab
PYTHONPATH=src OMP_NUM_THREADS=4 python tools/sim2sim.py \
  --ckpt logs/repro_20261103_s0/ckpt_003500.pt --motion dance1_subject1
```

Native export/playback has been checked with mjlab 1.2.0 / MuJoCo 3.8.1 / PyTorch 2.7.0
and with the locked training environment. Older actuator configs without a delay field are
treated as undelayed. Exports record dependency versions for reproducibility. Legacy full bundles
containing `.mjb` still require the MuJoCo version used to export that binary.

`--motion` accepts a clip name or a reference CSV path. List available clips with
`uv run python tools/sim2sim.py --list_motions`. Close the viewer or press Ctrl+C to stop;
`--speed 0.5` slows playback, and `--no_reference` hides the blue reference skeleton. A desktop display
is needed for the viewer.

Backspace or the viewer's Reset button performs a full manual restart at reference frame 0:
the player restores the reference pose and velocities and clears observation history and previous
actions before the next physics step. This avoids stepping the raw MuJoCo default pose, whose
root can be at ground height. Automatic reference repeats below do not perform this reset.

The selected reference repeats from frame 0 after its last frame. Physics state, observation history,
previous actions and policy control continue across every repeat, including after a fall. The loop
uses the original clip without blending the seam; a nonperiodic clip can have a discontinuous
end-to-start transition. Future goal frames near the end still clamp to the final frame, matching
training preprocessing. Reference wraparound is handled by the player for checkpoint-wide exports.

Every `--ckpt` invocation automatically builds a bundle under the checkpoint's own directory:

```text
<checkpoint directory>/exported/<checkpoint stem>/
  policy.onnx          # fp32 policy and normalizers; shared by all reference motions
  deploy.json          # training_args, PD/torque/armature, timing and observation/action layout
```

`deploy.json` includes all checkpoint training arguments under `training_args`, the exact actuator
settings, and relative paths/checksums for the original robot model and default reference. No meshes, binary
models, reference copies or playback scripts are generated. The repository player reconstructs the
same mjlab scene in memory and applies the recorded PD/limit/armature settings. Physics steps
are 5 ms with 4 substeps per 20 ms policy update. Playback uses nominal evaluation parameters without
domain randomization or observation noise. Raw observations go into ONNX; normalization is embedded
in the graph. ONNX takes `obs_history` (1, history, observation_dim) and `goal` (1, goal_dim),
and returns `actions` (1, num_joints). The player builds the selected motion's future goal features
with the same `MotionLib.goal` preprocessing used for training; their layout is recorded in `deploy.json`.
The exporter validates ONNX against the fp32 PyTorch policy on 64 inputs, including
loop boundaries. Native MuJoCo / fp32 trajectories can differ from MuJoCo Warp / bf16 training.

Export without opening a window, or verify two complete loops without a display:

```bash
OMP_NUM_THREADS=4 uv run --with onnxruntime python tools/sim2sim.py \
  --ckpt logs/repro_20261103_s0/ckpt_003500.pt --motion dance1_subject1 --export_only

uv run --with onnxruntime python tools/sim2sim.py \
  --bundle logs/repro_20261103_s0/exported/ckpt_003500 \
  --headless --cycles 2 --summary logs/sim2sim_check.json
```

An existing export can be played with `--bundle` to skip ONNX export. Add `--motion <path-or-name>`
to select another reference using the same ONNX, without generating more files. Without `--motion`,
the recorded default reference is used. Clip names resolve in the run's training motion directory,
then the robot's default motion directory. Minimal exports require this
repository, its original model/reference assets, mjlab, MuJoCo and ONNX Runtime for native playback.
Source checksums detect changed inputs. ONNX and its JSON parameters can be used by a separate
deployment controller with its own model/assets and reference goal preprocessing. Legacy exports
with embedded motions remain readable; re-export the checkpoint to enable reference selection.
The current native player supports stateless observations and undelayed built-in PD actuators.
Training's observation noise and randomization settings are preserved in `deploy.json` for reference.

## Attribution and licenses

- **Code.** BlinkMimic builds on [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (Chong Zhang,
  ETH Zurich) and [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) (Huy-Quang-Dao), both MIT-licensed;
  their notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Method.** SuperMimic (Liao et al., arXiv:2610.28480, 2026). InstantMimic (Choi, Leem, Won, arXiv:2609.09821,
  2026) for the GPU-native training loop. SuperTrack (Fussell, Bergamin, Holden, 2021) and SHAC (Xu et al., 2022)
  for learning through a differentiable model. BeyondMimic (Liao et al., arXiv:2508.08241, 2025) for the reward and the evaluation
  protocol. Muon (Jordan et al., 2024; Liu et al., "Muon is Scalable for LLM Training", 2025).
- **Also consulted.** [rethinking-supermimic](https://github.com/btx0424/rethinking-supermimic) (btx0424) and the
  SuperMimic reimplementations listed in [awesome-supermimic](https://github.com/miao-org/awesome-supermimic).
- **Simulation.** [mjlab](https://github.com/mujocolab/mjlab), [MuJoCo](https://mujoco.org),
  [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), [NVIDIA Warp](https://github.com/NVIDIA/warp)
  (Apache-2.0) and [PyTorch](https://pytorch.org) (BSD-3-Clause).
- **Data.** LAFAN1 motions by Ubisoft La Forge (Harvey et al., SIGGRAPH 2020), license **CC BY-NC-ND 4.0**; G1
  retargets and robot description by Unitree (BSD-3-Clause), via the Hugging Face dataset
  `lvhaidong/LAFAN1_Retargeting_Dataset`. The data are not included here. The GIF and trained checkpoints are
  derived from LAFAN1: non-commercial research use only, not under this repository's MIT License.

## Citation

```bibtex
@misc{blinkmimic2026,
  title  = {BlinkMimic: Whole-Body Motion Tracking for the Unitree G1 in Minutes on One GPU},
  author = {Chen, Fuyi},
  year   = {2026},
  url    = {https://github.com/fuyichen0725/blinkmimic}
}
```

Please also cite the works it builds on:

```bibtex
@article{liao2026supermimic,
  title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author  = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  journal = {arXiv preprint arXiv:2610.28480},
  year    = {2026}
}
@misc{zhang2026supermimicvibed,
  title  = {supermimic\_vibed: An Unofficial Reimplementation of SuperMimic},
  author = {Zhang, Chong},
  year   = {2026},
  url    = {https://github.com/zita-ch/supermimic_vibed}
}
@misc{instanttrack2026,
  title  = {InstantTrack: Whole-Body Motion Tracking for the Unitree G1 in 15 Minutes on One GPU},
  author = {Huy-Quang-Dao},
  year   = {2026},
  url    = {https://github.com/Huy-Quang-Dao/instantTrack}
}
@article{choi2026instantmimic,
  title   = {InstantMimic: A High Performance System for Learning Physics-based Skills in Seconds},
  author  = {Choi, Ikjun and Leem, Geonho and Won, Jungdam},
  journal = {arXiv preprint arXiv:2609.09821},
  year    = {2026}
}
@article{liao2025beyondmimic,
  title   = {BeyondMimic: From Motion Tracking to Versatile Humanoid Control via Guided Diffusion},
  author  = {Liao, Qiayuan and Truong, Takara E. and Huang, Xiaoyu and Tevet, Guy and Sreenath, Koushil and Liu, C. Karen},
  journal = {arXiv preprint arXiv:2508.08241},
  year    = {2025}
}
@misc{zakka2026mjlab,
  title         = {mjlab: A Lightweight Framework for GPU-Accelerated Robot Learning},
  author        = {Zakka, Kevin and Liao, Qiayuan and Yi, Brent and Le Lay, Louis and Sreenath, Koushil and Abbeel, Pieter},
  year          = {2026},
  eprint        = {2601.22074},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
@inproceedings{todorov2012mujoco,
  title     = {MuJoCo: A physics engine for model-based control},
  author    = {Todorov, Emanuel and Erez, Tom and Tassa, Yuval},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems},
  pages     = {5026--5033},
  year      = {2012}
}
@misc{mujocowarp2025,
  title  = {MuJoCo Warp: GPU-accelerated MuJoCo with NVIDIA Warp},
  author = {{Google DeepMind and NVIDIA}},
  year   = {2025},
  url    = {https://github.com/google-deepmind/mujoco_warp}
}
@article{harvey2020robust,
  title   = {Robust Motion In-betweening},
  author  = {Harvey, F{\'e}lix G. and Yurick, Mike and Nowrouzezahrai, Derek and Pal, Christopher},
  journal = {ACM Transactions on Graphics (Proceedings of ACM SIGGRAPH)},
  volume  = {39},
  number  = {4},
  pages   = {60:1--60:12},
  year    = {2020}
}
@misc{jordan2024muon,
  title  = {Muon: An optimizer for hidden layers in neural networks},
  author = {Jordan, Keller and Jin, Yuchen and Boza, Vlado and You, Jiacheng and Cesista, Franz and Newhouse, Laker and Bernstein, Jeremy},
  year   = {2024},
  url    = {https://kellerjordan.github.io/posts/muon/}
}
@article{liu2025muon,
  title   = {Muon is Scalable for LLM Training},
  author  = {Liu, Jingyuan and Su, Jianlin and Yao, Xingcheng and Jiang, Zhejun and Lai, Guokun and Du, Yulun and Qin, Yidao and Xu, Weixin and Lu, Enzhe and Yan, Junjie and others},
  journal = {arXiv preprint arXiv:2502.16982},
  year    = {2025}
}
```

## License

MIT ([LICENSE](LICENSE)). Copyright (c) 2026 Fuyi Chen; portions Copyright (c) 2026 Huy-Quang-Dao (InstantTrack) and
(c) 2026 ETH Zurich, Chong Zhang (supermimic_vibed). Data-derived files are excluded; see above.

### F1 sitting motions with per-clip seats

`f1_25dof_linkage` automatically loads `chairs.json` from `--motion_dir`.
The calibrated configuration for `data/motions/sit_f1` is also stored in
[`configs/sit_f1_chairs.json`](configs/sit_f1_chairs.json). Each environment has a
fixed collision box selected by its reference clip. New training defaults to
`--chair_geometry solid`: the box extends from the floor to the seat top and
resizes with randomized height. With chairs, `--ankle_chair_weight` defaults to
`0.5`: ankle pitch/roll link contacts with the chair above 1 N cost 0.01 per
side per policy step, counted once across all four physics substeps. Ground
contacts are excluded. Old checkpoints retain their saved thin seats for
playback; `--chair_geometry solid` explicitly overrides playback geometry.
Use a new run for the new geometry/reward, or explicitly select
`--chair_geometry seat --ankle_chair_weight 0 --seat_slide_weight 0` for the legacy recipe. Add
`--chair_height_range 0.45 0.62` to independently sample the seat height at each
training reset while retaining the original references and policy observations.
Add `--chair_distance_range 0.10 0.30` to independently randomize the seat's
nearest-leg collision-surface clearance at each clip's standing first frame.
The seat moves along its heading and remains fixed throughout the episode;
this can be combined with height randomization.
Add `--chair_thickness_min 0.02` with `--chair_geometry solid` to sample thickness
uniformly from 2 cm to the sampled seat-top height at each sitting-clip reset.
The seat top stays fixed, while geometry, collision bounds, and privileged
context reflect the sampled thickness. Distance calibration includes thickness;
policy observations remain unchanged. Playback can set `--chair_thickness 0.02`.
Use `--disable_pushes` for a separate training task without scheduled random
root velocity kicks; all other domain-randomization terms remain active and the
choice is stored in the checkpoint.
For mixed libraries such as `data/motions/seed_f1_npz`, list only sitting clips
in `chairs.json`: other clips have no seat interactions and retain their normal
reset sampling and pose noise. Both chair randomizations apply only to configured
clips. The [mixed training commands](docs/sit_f1_chairs.md#混合训练坐姿有椅子其他动作无椅子)
use 2048 environments and smaller replay/update batches.
Checkpoints retain the scene
configuration for evaluation and native playback. See
[setup, geometry, reset behavior and preview commands](docs/sit_f1_chairs.md).

```bash
PYTHON=.venv/bin/python bash scripts/train.sh logs/f1_sit \
  --robot f1_25dof_linkage --motion_dir data/motions/sit_f1 --num_envs 4096 --seed 42
OMP_NUM_THREADS=4 MUJOCO_GL=egl .venv/bin/python tools/preview_sit_chairs.py
```

F1 chair training also defaults to `--seat_slide_weight 0.5`: penalize actual butt contact-point sliding on the seat top. The bounded cost is averaged over four physics steps and learned by a world-model cost head; policy observations are unchanged. Set it to `0` for older training objectives. See [seated slip details](docs/sit_f1_chairs.md#臀部座面滑动惩罚).

For non-sitting F1 training, use `--motion_dir data/motions/f1_npz_nosit`.
Add `--in_place_motions march_in_place_natural_arms_loop` to apply bounded
horizontal drift cost and a 15.25 cm lateral foot-spacing bonus only to that clip, without changing
policy observations or the other clips. The free position radius defaults to
5 cm. See the [training command and in-place reward details](docs/f1_nosit_in_place.md).

Add `--foot_landing_weight 0.5 --foot_landing_speed_std 0.5` to penalize pre-impact
sole velocity on ground touchdown for **all** motions. The detector uses consecutive
5 ms physics samples and triggers only on no-contact → contact, never on continuous
support. See [the definition, training command, and diagnostics](docs/foot_landing_reward.md).
