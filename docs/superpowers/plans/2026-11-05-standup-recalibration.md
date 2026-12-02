# Recalibrate chairs before stand-up reference optimization

Authorized by user: delete prior result set; preserve original motions and chair heights; recalibrate each chair's XY; establish new unchanged-motion baselines; optimize rising ankle/knee/waist RMS and peaks with the calibrated chair fixed.

- Deleted obsolete results/f1_reference_dynamics_20261105 and data/motions/sit_f1_dynamics_opt. Original source hashes recorded in results/f1_standup_recalibrated_20261105/source_hashes.json.
- Calibration changes XY only, screens all reference frames for premature/leg-blocking chair collisions, then measures seated load/contact with the unchanged learned controller. Selection does not use torque reduction.
- Optimization edits the reference itself (timing, seated foot repositioning through IK, preparatory pelvis forward displacement and trunk lean), rather than adding hidden policy target offsets or torque unloading. Keep the saved actor and PD unchanged. The revised reference is what the actor evaluates and what is exported.
- Compare complete preparation/rise/recovery using the same calibrated chair. Record motor and joint torque at 200 Hz, RMS and unfiltered absolute peaks, duration, seat load, foot motion, collisions, final recovery. Reject invalid trials; report any unresolved peak or per-joint tradeoff.
- Export original-motion calibrated baseline directory independently from accepted optimized references; preserve source data. Render actual baseline/optimized physical rollouts, with chair collisions visible.
- Validate loading, source hashes, chair invariance, source-time windows and acceptance accounting; document limits of single-policy nominal simulation.

## Final evidence and remaining objective

- Original hashes preserved; obsolete result/motion directories deleted.
- Four chairs calibrated with heights/yaw/dimensions unchanged, full-reference chair collision scans passed.
- Low-chair full tracking did not reliably sit; the controlled comparison instead uses the same seated start (support end minus 3 s), 2 s settling, .4 s before first edit and .2 s policy lookahead. Actual initial qpos/qvel match exactly for verified finalists.
- 002, 006, 007 passed the seated-start candidate gates and independent 200 Hz contact scans; reference and projected-reset scans have zero penetration and zero linkage projection. 005 remains original: its small-improvement candidate violated the post-smoothing 3 mm foot constraint.
- Complete delivered sequences were separately replayed. 006/007 sit and rise under the saved tracker; 002/005 still fail to sit before preparing to rise. These failures are reported, not hidden by the seated initialization.
- Peak/RMS values recomputed from actual torque arrays by independent reviewer. Renderer now reads the final selected folder; final reference foot constraints include post-smoothing FK. Baseline005 contact and006 joint-limit deficiencies are explicitly disclosed.
- Knee peaks still reach 60 Nm. This main user objective is **not achieved**; slower candidates that reduce knees transfer load to waist/ankles or worsen contact, and were rejected. No claim of global optimality or completed full-task dynamics optimization.
- Three actual-physics comparison videos, per-joint/motor plots and detailed report delivered. No new GPU training started.
