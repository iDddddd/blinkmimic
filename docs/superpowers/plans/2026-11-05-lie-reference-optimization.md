# Lie reference optimization implementation plan

**Goal:** Try both user-approved routes for both lie_f1 clips: preserve the main movement with modest retiming, and allow larger posture/support changes to reduce effort.

**Architecture:** Offline contact-aware trajectory optimization using the existing F1 inertial/collision model and linkage mappings. MuJoCo inverse dynamics includes contact forces; the six unactuated root forces remain explicit feasibility residuals, never applied actuators. Sparse trajectory fitting balances feasibility, normalized whole-body and emphasized ankle/knee/waist torque, smoothness and deviation. A wider search also seeds delayed arm release. Export separate candidates and independently assess dense trajectories and forward tracking. Reject physical-success claims when any feasibility/tracking check fails.

**Tech stack:** NumPy, SciPy, MuJoCo, existing Torch linkage geometry, unittest, matplotlib, ffmpeg.

**Scope:** User approved both routes in chat. Existing uncommitted F1 code is required; work in place with uniquely named new files. Keep source motions and existing training/controller code untouched. Do not commit unrelated workspace changes.

- [x] Add tests for quaternion differentiation, inverse-dynamics unsupported-base detection, motor virtual-work conversion and time-integrated effort accounting.
- [x] Add `src/blinkmimic/lie_dynamics.py`: model setup, motion sampling/differentiation, contact-aware inverse evaluation, feasibility and effort metrics, forward rollout diagnostics.
- [x] Add `tools/optimize_lie_reference.py`: bounded sparse optimization, conservative/free support seeds, provenance, per-route exports. Measure actual output sampling, not only optimizer knots.
- [x] Run both routes on both clips, record unsuccessful candidates as well as improvements; never select low torque at the expense of silently ignoring base residuals.
- [x] Add `tools/report_lie_reference.py`: Chinese report, joint/motor plots, paired videos with explicit distinction between kinematic previews and forward simulation.
- [x] Run targeted numerical and I/O regression tests, inspect output previews, compare source hashes and deliver paths and limitations.

## Acceptance rules

- Include preparation through final standing, with no idle-duration dilution. Report duration, torque RMS, absolute peaks and integrated squared torque separately.
- Six focus joint indices are 3, 4, 9, 10, 12, 13 in the named F1 ordering. Waist motors are coupled; report them separately from waist pitch/roll joint torque.
- Conservative route limits duration to 1.3 times the original rise. Free route can increase duration up to 1.6 and use larger pose changes/arm timing changes.
- Nonzero base wrench, penetration, slipping, actuator infeasibility and failed forward tracking are disclosed and disqualify validated-success status.
- Exported candidates retain schema-v1 named NPZ compatibility and include status/provenance; unsuccessful optimization is not labeled a validated low-effort motion.

## Experiment outcome

26 numerical, F1 I/O and linkage regression tests passed. Independent review found and prompted fixes for acceleration checkerboarding/endpoints, quaternion log branch continuity, overspeed braking and forward-rollout validation. No existing training/controller files or original motions were modified.

Six final searches were attempted: conservative x2 (45 evaluations), delayed-arm free x2 (45), and original-arm-timing free x2 (35). Four representative candidates and two rejected delayed-arm trials are retained in `results/lie_reference_optimization_20261105/final`. Dense inverse and forward checks reject all four selected candidates. Ground penetration improved to approximately 1.6–2.2 mm, but root-force RMS remains approximately 197–219 N and motor torque peaks remain above limits; 005 still has self-penetration. The diagnostic forward tracker also failed.

This completes the requested two-route experiment, not successful low-effort motion generation. No validated-success or real torque-reduction claim is made. Further work requires explicit contact-sequence/contact-force planning and a suitable lie_f1 tracking controller.
