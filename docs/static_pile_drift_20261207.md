# E8 static pile drift validation (2026-12-07)

Specification E8: **static pile drift ≤ 5 % change in pile height over 10 s**.
Result: **40/40 held-out test scenes pass**. Drift: mean 2.93 %, median 2.95 %, max 3.49 % (scene 143), min 2.02 %.
Output: `outputs/experiments/static_pile_drift_20261207_01/` (`per_scene.csv`, `summary.json`).

## Method

- **Scenes.** The 40 held-out scenes of the official SmolVLA/π0.5 40k evaluation:
  `outputs/final_result/benchmark/scene_setup/manifest.json` and `references/export_episode_XXXX.json`.
  The 40 reference SHA-256 values match the manifest. Each scene uses its own `policy_seed` (20261118–20261157).
- **Simulator.** This is a hash-verified copy of
  `smolvla_pi05_repaired40k_test40_20261126_01/frozen_sources`. All 39 source hashes in the production
  `provenance.json` match. The environment comes from the frozen `evaluation_environment()`: coarse Newton MPM
  (20 cm grid, 15 cm spacing, friction 0.68, 120 Hz MPM, 2 substeps per 60 Hz physics tick, 12,000 point
  budget, 16,384 grid capacity, CUDA graph execution, sleep disabled) and sand amount 9.
  `simulation_settings` match the production `config.json` exactly. The run also uses the production simulator
  flags: fresh simulator per scene, headless, every physics tick rendered, 8 CPU threads, and the per-GPU shader cache.
- **Settle (before t0).** This is the evaluator's startup procedure in `run_simulation.py`. The MPM points are
  created while the excavator is lifted 7 m clear. Then 240 physics frames run at 60 Hz (4.0 s). The generation
  walls do not collide under Newton. After that the walls are removed and the recorded pose and joints are
  restored with the timeline paused. **t0 = MPM time 4.0 s after material creation**, after the bridge handshake
  has fixed the source-ID ledger. t0 is reached about 100 s of wall time after the Isaac launch.
- **Hold.** The ordinary lockstep TCP bridge receives 100 commands of `{"joint_velocities":[0,0,0,0]}` (10 Hz,
  6 physics ticks each). Zero velocity keeps the position target constant: the commanded target changed by
  0 rad and the measured joints moved at most 1.3e-4 rad. The MPM clock confirms that the window between t0 and
  t1 is exactly 10.000 s.
- **Measurement.** The source points are the simulator's own ledger
  (`newton_source_material_ids_excluding_initial_bucket_and_truck`). In every scene this was all 10,563–10,580
  material points: none started in the bucket or truck, the same as the production run. Positions are read
  through `scripts/static_pile_drift_probe.py`. This wrapper runs the unmodified `run_simulation.py` and adds a
  read-only loopback channel that returns the solver's host copy of the material points. h is the 95th
  percentile of point height above the floor (z = 0); drift = |h(t1) − h(t0)| / h(t0).

## Results (40 scenes)

| Quantity | Mean | Median | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| Drift of p95 height (%) | 2.93 | 2.95 | 2.02 | 3.49 |
| h(t0), p95 height (m) | 0.608 | 0.608 | 0.600 | 0.613 |
| h(t0+10 s) (m) | 0.590 | 0.590 | 0.584 | 0.597 |
| Mean point height t0 → t1 (m) | 0.205 → 0.198 | | | |
| Centre-of-mass height change (mm) | −6.7 | −6.9 | −7.5 | −5.5 |
| Median point displacement (mm) | 5.8 | 5.9 | 4.4 | 6.5 |
| 95th-percentile displacement (mm) | 27.8 | 28.1 | 24.2 | 30.8 |
| Points moved > 1 cm (%) | 29.6 | 30.4 | 22.7 | 33.7 |
| Points moved > 5 cm (%) | 0.67 | 0.68 | 0.36 | 0.95 |
| Source points | 10,573 | | 10,563 | 10,580 |
| Point mass (kg) | 5.325 | | 5.322 | 5.328 |

Every scene had a lower pile at t1 than at t0. The centre of mass moved horizontally by at most 0.65 mm.
Measured from the evaluator's first observation (after one zero command), the 10 s drift is almost the same:
mean 2.91 %, max 3.49 %.

**Bucket clearance.** In every scene the bucket starts with its tip 5.46 m above the floor. The nearest source
point is at least 4.52 m from the tip. No soil was in the bucket, and the bucket–soil contact force stayed at
0 N from material creation to t1. No scene started with the bucket touching the soil.

## Interpretation and caveats

- Every scene passes, but the margin is moderate: the worst scene uses about 70 % of the 5 % limit. The pile is
  **not at rest** at t0. It slumps slowly and the slump slows down. The p95 height drops 10.2 mm in the first
  5 s and 7.6 mm in the second 5 s (37/40 scenes slow down). The fastest point moves at 2.4 cm/s early and
  1.4 cm/s late. This is creep from the solver after a 4 s settle, not a collapse. The result therefore
  describes the pile as the evaluator presents it at episode start, not a fully equilibrated pile.
- h is about 0.61 m, which is much lower than the 6.47 m sand "fill height" in the log. That value is the
  generation envelope, not the settled pile.
- The simulation is deterministic. Scene 2 was measured once on each GPU in separate launches, and the saved
  positions were bitwise identical.
- No scene needed a retry. Two launch errors happened before any scene ran and are not counted as measurements:
  a path bug in the new controller and a missing log directory. See `RUN_NOTES.json`.

## Files and provenance

New files: `scripts/measure_static_pile_drift.py` (controller and per-scene runner) and
`scripts/static_pile_drift_probe.py` (read-only position channel). No shared or frozen file was modified.
The output directory contains `per_scene.csv`, `summary.json`, `settings.json`, `hashes.json` (script,
reference, manifest and frozen-source hashes), `commands.json`, `RUN_NOTES.json`, `attempts.json`, and
`logs/controller.log`. For each scene, `scenes/scene_XXXX/attempt_01/` contains `result.json`, `steps.jsonl`,
`simulator.log`, `kit_seed_*.log`, `material_positions.npz` (every 1 s plus t0+0.1 s and t1+0.1 s),
`scene_context.json`, `contract.json`, and overview/camera PNGs. The smoke test is in `smoke_test/`.
