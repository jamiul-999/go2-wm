# Execution plan: Phases 1–5

This is the implementation and experiment checklist. A checked code item is not evidence that a simulator experiment has run.

## Phase 1 — Go2 simulation bring-up

**Goal:** a known-good Go2 locomotion policy runs in the pinned simulator, and the project can read its observations/actions.

1. Set up the official unitree_rl_mjlab checkout in Kaggle or another compatible runtime.
2. Pin the commit and verify the Go2 flat task exists.
3. Load a documented pretrained/trained Go2 locomotion policy; record checkpoint source and SHA-256.
4. Inspect observation/action dimensions and ordering from source/config.
5. Run a short visual smoke test: stand, forward/backward, lateral motion and yaw commands where supported.
6. Build the adapter described in GO2_MJLAB_INTEGRATION.md.
7. Save a small smoke-test rollout and prove terminal transitions are not replaced by auto-reset observations.

**Exit criteria:** repeatable Go2 rollout, verified controller and action semantics, aligned transition logs. No dataset-scale generation yet.

## Phase 2 — simulator inspection and baseline validation

1. Export the exact robot/task/actuator/sensor configuration.
2. Record timestep, control decimation, solver, contact settings and terrain.
3. Verify joint names/order, limits, actuator scales and observation normalization.
4. Run standing and controlled locomotion tests; inspect finite values, falls, contacts and tracking error.
5. Document which parameters are known from model files, which are randomized, and which are unvalidated against hardware.
6. Save a versioned nominal config and validation report.

**Exit criteria:** reproducible simulator configuration and documented limitations. Do not call simulator inspection physical calibration without real-robot evidence.

## Phase 3 — dataset generation

Start with a 10-episode pilot, then a 100-episode pipeline test. Expand to roughly 500–1,000 episodes only after measuring throughput, storage and episode diversity. These are planning targets, not guarantees or statistically sufficient sample sizes.

Each episode stores aligned arrays:
- `obs`, `actions`, `rewards`, `next_obs`, `terminated`, `truncated`
- optional `ground_truth_obs` for evaluation only
- optional `rgb`/`depth` and matching `frame_timestamps`
- strictly increasing `sim_timestamps`, when available
- episode metadata: seed, task, controller hash, domain parameters, terrain and config identifiers

High-level command and low-level actuator action should be separate named fields in the adapter's observation/action mapping or metadata. If both are included in `actions`, document the exact concatenation/order and keep a separate command dataset where practical.

Suggested behaviors: stand, forward/backward, lateral, turning, combined commands, acceleration/deceleration and command transitions. Use smooth command schedules, not independent white-noise commands every frame.

Randomization candidates: ground friction, mass/centre of mass, motor strength, joint damping, terrain, pushes, sensor noise and latency. Start with nominal flat-ground data; add one randomization group at a time. Define OOD parameter ranges before collecting held-out test episodes.

Use HDF5 with one group per complete episode. Do not split an episode across files if it complicates provenance. Write an episode manifest with split and domain metadata. Validate terminal observation handling for auto-reset vector environments.

**Exit criteria:** reproducible dataset, complete manifest, validated transition alignment, known modality coverage and episode-level splits.

## Phase 4 — EDA and data quality

Run `go2wm-validate --shard PATH`, then `go2wm-eda --shard PATH`. Extend analysis with plots in the experiment notebook:
- episode lengths, return and termination/fall rates
- state/action/command histograms and temporal traces
- joint/base velocity and contact distributions
- missing/NaN/Inf/constant features
- episode boundary and timestamp monotonicity checks
- train/validation/test-ID feature distributions
- held-out OOD parameter and observation distributions
- image dimensions, frame rate and sensor-to-simulation timestamp alignment when vision exists

Inspect correlations and command coverage; detect reset leakage and accidental episode overlap. Use episode-level splits, not timestep-level random splits.

**Exit criteria:** EDA report, clean split manifest, explicit ID/OOD definition and known dataset limitations.

## Phase 5 — probabilistic ensemble baseline

Train an ensemble of Gaussian MLP dynamics models. Inputs are normalized `[obs_t, action_t]`; targets are `[obs_{t+1} - obs_t, reward_t]`. Train normalization statistics on train episodes only. Each member predicts a mean and log variance and is trained with Gaussian negative log likelihood.

Example:
```bash
go2wm-split --shard outputs/pilot.h5 --output outputs/split.json --seed 2026 --ood-ids ep_ood_001,ep_ood_002
go2wm-train-ensemble --shard outputs/pilot.h5 --split outputs/split.json --output checkpoints/ensemble.pt --members 5 --epochs 50
go2wm-evaluate-ensemble --shard outputs/pilot.h5 --checkpoint checkpoints/ensemble.pt --split test_id
```

The checkpoint stores the split manifest and normalization statistics; evaluation reuses those exact test episode IDs. Report state-delta RMSE, reward RMSE, predictive variance and ensemble disagreement. Also inspect calibration (e.g. empirical coverage of predictive intervals) before interpreting uncertainty.

**Important boundary:** ensemble disagreement is only an epistemic-uncertainty proxy. Phase 5 does not yet train a decision-risk recognizer, compute counterfactual MPC regret, prove that uncertainty predicts action-ranking changes, or validate sim-to-real transfer. Those are subsequent phases.

## Compute strategy

Run a tiny smoke test first. Profile memory, simulation throughput, HDF5 size and training time before scaling. Kaggle GPU availability and CUDA compatibility vary; check the actual assigned GPU and upstream dependency matrix rather than assuming every GPU type supports the selected MuJoCo-Warp/CUDA stack. Keep a CPU-compatible data/EDA path.
