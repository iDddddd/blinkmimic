# Lie contact replanning implementation plan

**Goal:** Replan hand/knee/foot support transitions for both lie_f1 clips, then reduce full-body and ankle/knee/waist effort without fictitious base support.

**Authorization:** User explicitly requested this next step after the prior two-route experiments failed physical validation. Continue in the existing workspace, retaining prior experiments and original motion files.

**Architecture:** Explicit contact schedules and contact-force variables replace the previous implicit-contact-only search. First establish feasible supported key poses, then interpolate/optimize constrained phases with overlap before contact release. Use floating-base force/moment balance, unilateral friction constraints, motor-side bounds and nonpenetration. Record planned forces separately from actual MuJoCo contact forces. Dense verification and free-base forward rollout remain mandatory; a force allocation alone is not a verified executable trajectory.

**Files:** New `src/blinkmimic/lie_contacts.py`, `tools/replan_lie_contacts.py`, `tests/test_lie_contacts.py`; reuse existing `lie_dynamics.py` metrics. Save experiments to `results/lie_contact_replanning_20261105`.

- [x] Test force allocation against supported, unsupported and friction-infeasible examples; contact-schedule release must preserve overlap.
- [x] Implement contact patches, explicit force allocation and support geometry diagnostics with sparse QPs.
- [ ] Establish hand/knee/foot key poses with prescribed support, collision and joint-limit checks. Treat 005 rolling support separately.
- [ ] Plan continuous contact phases with stationary loaded contacts, swing clearance and zero outgoing load before release.
- [ ] Optimize feasible trajectories for full-body motor and joint effort, emphasize ankle pitch, knee and waist pitch/roll, and validate full preparation-to-standing intervals.
- [x] Export NPZ candidates, contact schedules/forces, comparisons and an honest report of all feasibility and forward-rollout results.

## Recorded outcome

Final report: `results/lie_contact_replanning_20261105/final/REPORT.md`.
Both full-rise candidates fail actual forward checks. A separate feet-supported-to-standing segment reaches upright standing with bounded motors and zero measured joint-limit violation using the experimental guarded QP tracker, but has loaded slip and torque chatter. It is not a complete lying-to-standing reference and is not training-ready. The unfinished checklist items remain open; no full-motion effort-reduction claim is made. Original motion hashes match the initial snapshots.

Verification: 42 relevant numerical/contact/motion-I/O/linkage tests passed; optional dependencies are locked. Review corrected the friction cone, floating-contact tolerance, sphere tangency, hard motor feasibility, and forward validation gaps. Actual contact loads and loaded slip are recorded separately from planned forces, with peak checks at every physics step.

## Validation

No base actuator, no ground/robot geometry changes to make a candidate pass, no hidden root force. Friction is the nominal model value. Original reference/previous experiment files remain unchanged. Report motion duration, RMS, peaks and integrated squared torque. Keep initial preparation and final recovery in the measurement window. Candidate status is not promoted merely because the QP solver converges.
