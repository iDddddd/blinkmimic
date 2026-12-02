# Sitting references with per-clip chairs

User-approved specification: bind a fixed backless stool to each of the four sit_f1 clips, set it on every reset, supply relative scene context to the world model/critic, mirror it consistently, keep evaluation/native playback consistent, validate reset contact, and record reference collision previews.

## Implementation

- [x] Add validated `chairs.json` discovery/snapshot and shared chair geometry. Use one mocap seat per world; all clips share seat dimensions, with per-clip fixed XY/top height/yaw. Calibrate the initial estimates against full-motion MuJoCo collision queries.
- [x] Add raw world chair context to replay and transform it relative to the current/predicted root at every world-model/critic call. Mirror chair Y and yaw, preserve existing policy observation layout for these fixed references.
- [x] Set chair poses from clip IDs in both reset paths, retain them within episodes, and implement masked/capturable contact-safe reset handling near the seat.
- [x] Persist configuration in checkpoints, verify resume compatibility, rebuild the same chair for evaluation and native export/playback.
- [x] Add behavior/integration tests for clip mapping, fixed placement, context invariance, mirrored scenes, reset collisions and CUDA Graph collection. Run short training and nominal export checks.
- [x] Create a reproducible full-motion reference preview tool with contact overlays and per-frame collision statistics. Record four MP4s and a combined overview, inspect rendered frames, document parameters, commands and limitations.

## Initial geometry estimates

| Clip | Support XY | Seat top | Yaw degrees |
| --- | --- | --- | --- |
| sit_002_FBX | .327, -.248 | .460 | -4.9 |
| sit_005_FBX | -.600, -.737 | .469 | -1.6 |
| sit_006_FBX | -.467, -.508 | .597 | -4.3 |
| sit_007_FBX | -.487, -.498 | .611 | -3.8 |

Initial full seat dimensions: depth .35, width .40, thickness .05 m. These are estimates, not accepted final poses; all frames and support intervals must be checked. Reference playback is kinematic (`mj_forward`), not a trained controller or proof of dynamic stability. Existing workspace modifications remain in place.


## Final calibration and validation

Initial geometry was rejected: hands/thighs penetrated by up to 47 mm. Final common
seat dimensions are .28 × .28 × .04 m, shifted .10 m backward in each clip's heading,
with seat tops .4585, .4675, .5955 and .6095 m. Configuration is recorded in
`configs/sit_f1_chairs.json` and `data/motions/sit_f1/chairs.json`.

Nonzero seat margin was rejected by MuJoCo-Warp MULTICCD; margin is now zero.
Full reference scans (4119 frames) and projected reset scans detected zero seat
penetration. Positive pelvis-seat gaps and contact counts are reported separately.
Near-seat reset pose noise is suppressed conservatively; velocity noise is retained.
This is documented as a calibrated-reference rule, not a general collision projector.

Nine chair tests passed, including CUDA Graph masks and random reset collision
checks. The full suite ran 61 tests (one skipped), before the final additional
renderer regression test. Eight small training iterations exercised compiled,
mirrored WM updates, critic/policy updates and collection/reset CUDA graphs.
Checkpoints are finite; export/ONNX consistency, native playback with all four
chair poses, and evaluation trajectory rendering passed. This smoke policy is
not trained to solve the sitting motions.

Independent review found the unsupported margin and missing auxiliary playback/
rendering paths; all were fixed. Renderer duplicate ground planes were removed.
Videos and collision reports are in `results/sit_chairs_preview`; see
`docs/sit_f1_chairs.md` for commands, limits and precise contact interpretation.
