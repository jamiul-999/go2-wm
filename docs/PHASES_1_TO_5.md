# Revised execution plan

This checklist separates software scaffolding from experiments actually run. Read RESEARCH_DESIGN.md first for hypotheses, regret definition and evaluation rules.

## Phase 1 — Go2 simulator and controller bring-up

Implementation assets:
- Kaggle notebook: `notebooks/01_go2_phase1_kaggle.ipynb`
- Kaggle operator guide: `docs/KAGGLE_PHASE1.md`
- Checkpoint-backed rollout recorder: `scripts/phase1_rollout.py`

Execution:
1. Run the Kaggle notebook with Internet enabled and a compatible CUDA GPU (prefer T4; current Warp/MuJoCo-Warp may not support older P100-class hardware).
2. Clone and record the exact official `unitree_rl_mjlab` commit used for the experiment.
3. Install the exact upstream-pinned dependencies and verify `pip check`.
4. Confirm `Unitree-GO2-Flat` is registered.
5. Train a Go2 flat-ground velocity policy using the upstream PPO configuration; preserve the checkpoint and training log. No pretrained checkpoint is assumed.
6. Load the checkpoint using the task's registered runner and run a short rollout.
7. Save observation groups, actions, rewards, terminal flags and a manifest. Disable auto-reset during this validation rollout so terminal observations are not replaced by a new episode's initial state.
8. Inspect the numerical arrays and visual recording if offscreen EGL rendering is available.

**Deliverables:** pinned environment record, training log, controller checkpoint, rollout NPZ/manifest and optional MP4.
**Exit gate:** completed training, successful checkpoint load, finite aligned rollout data, and visually plausible standing/walking/turning behavior. If any item is unverified, Phase 1 remains in progress. No dataset-scale generation.

## Phase 2 — Simulator characterization and evidence-based validation
1. Export robot, actuator, sensor, contact, terrain and task configuration.
2. Record masses/inertias/COM, joint limits, damping/friction, actuator limits/scales, timestep, decimation, solver/integrator and sensor rates.
3. Test standing stability, command tracking, bounds, contact behavior, falls and reset behavior.
4. Separate documented model parameters, chosen simulator parameters, randomized parameters and unknown physical assumptions.
5. Compare with trustworthy Go2 hardware specifications/logs only if available. Simulator-only inspection is not physical calibration.

**Deliverables:** versioned nominal configuration, parameter inventory, baseline test report and limitations.
**Exit gate:** repeatable nominal simulation with known configuration and no unexplained control/logging failures.

## Phase 3 — Data protocol and pilot
Freeze a protocol defining high-level planner action, fixed low-level policy, model-input observations, evaluation-only ground truth, scenarios, randomization, OOD ranges, schema, timestamps and splits.

Collect a small pilot (e.g. 10 episodes) on nominal flat terrain: standing, forward/backward, lateral, turning, combined commands and smooth transitions. Verify units, alignment, terminal-state handling and storage.

Store observation, action, reward/cost, next observation, terminated/truncated, timestamps, episode metadata and optional ground truth. Keep high-level commands and low-level actuator actions separate. Ground truth must not leak into model inputs.

**Deliverables:** protocol/config, pilot HDF5, episode manifest and validation report.
**Exit gate:** every transition is interpretable and aligned; ground-truth leakage is ruled out.

## Phase 4 — Dataset expansion, quality control and EDA
1. Run a 100-episode pipeline test and profile throughput, storage and failure rate.
2. Expand only when justified by learning curves and scenario coverage; 500–1,000 episodes is a planning range, not a statistically sufficient target.
3. Collect nominal/ID data first. Progressively add friction, mass/COM, motor strength, damping, pushes, terrain and sensor noise/delay. Record every sampled value.
4. Predefine OOD ranges and collect them separately. Keep pilot/calibration data out of final test.
5. Validate missing/NaN/Inf, dimensions, timestamps, reset boundaries, transition alignment, episode completeness and camera alignment if applicable.
6. EDA: return/length/failure distributions, command/action/state coverage, temporal traces, contact statistics, correlations and ID/OOD shifts.
7. Split by complete episode into train/validation/test-ID/test-OOD.

**Deliverables:** versioned dataset, manifests, EDA and data-quality reports.
**Exit gate:** no episode leakage, reproducible splits, scenario coverage and known data limitations.

## Phase 5 — Deterministic action-conditioned dynamics baseline
Train a deterministic MLP on numeric proprioception and action/command input. Predict next-state delta and reward/cost. Normalize on training episodes only. Evaluate one-step and multi-step rollout prediction.

**Purpose:** establish point-prediction baseline and verify the training/evaluation pipeline.
**Deliverables:** checkpoint, config, learning curves, ID/OOD metrics and error-by-horizon plots.
**Exit gate:** reproducible evaluation on held-out episodes. This model does not provide calibrated uncertainty.

## Phase 6 — Probabilistic action-conditioned ensemble
Train Gaussian MLP members using episode-level bootstrap. Each predicts mean and variance for next-state delta and reward/cost. Report within-member variance and between-member disagreement separately.

Evaluate one/multi-step prediction, predictive interval coverage/sharpness, calibration by condition/horizon, OOD degradation and inference cost. Compare with Phase 5 on identical splits.

**Deliverables:** ensemble checkpoints and uncertainty diagnostics.
**Exit gate:** reproducible results and a clear account of what uncertainty measures and misses. Disagreement is not decision risk.

## Phase 7 — Action-conditioned JEPA-style model
Begin only after Phases 5–6 are stable.
1. Define observation encoder and target latent representation.
2. Predict future latent state conditioned on the same high-level action sequence.
3. Start with the simplest feasible modality; add RGB only after camera synchronization and compute feasibility are verified.
4. Evaluate latent prediction and downstream physical/decision metrics. Do not equate latent loss with state RMSE.
5. Add a JEPA ensemble only as a follow-on if justified; a single JEPA model is not inherently probabilistic.

**Deliverables:** model/checkpoint, training protocol, compute profile and matched comparison.
**Exit gate:** reproducible action-conditioned prediction and fair comparison. If blocked by compute, report it and continue with the ensemble core.

## Phase 8 — MPC candidate set and counterfactual regret dataset
1. Define MPC cost, horizon, replanning frequency, constraints and candidate-sequence generator.
2. Sample initial states from held-out episodes/conditions.
3. Score the same candidate sequences with each learned model; record predicted costs and selected sequence.
4. Evaluate candidates in the simulator from equivalent copies/resets of the same initial state. Control seeds/disturbances; use paired/repeated rollouts if stochasticity matters.
5. Compute finite-set regret: simulator cost of model-selected candidate minus minimum simulator cost among evaluated candidates.
6. Choose epsilon on validation data; retain continuous regret and high-regret labels.
7. Store actual outcomes as targets/audit fields only, never as risk-estimator input features.

**Deliverables:** MPC config, candidate-set specification, decision dataset and label audit.
**Exit gate:** reproducible labels, explicit finite-set scope and no future/outcome leakage.

## Phase 9 — Decision-aware risk recognition and calibration
Compare uncertainty-only threshold, decision-margin/action-ranking baseline and combined pre-decision estimator using model predictions, ranking margin, uncertainty and predicted constraint proximity.

Predict high-regret probability and/or continuous regret. Tune only on validation. Test on untouched ID and OOD episodes. Report AUROC/AUPRC, Brier/log loss, reliability diagrams, calibration error, false-negative rate, selective risk and risk-coverage curves.

**Deliverables:** estimator checkpoints, feature audit and calibration report.
**Exit gate:** establish whether pre-decision features improve detection over uncertainty-only baselines; report calibration/OOD failures honestly.

## Phase 10 — Planner intervention and ablations
Compare standard MPC, uncertainty-triggered fallback and decision-risk-triggered fallback. Define fallback before evaluation (e.g. shorter horizon, conservative verified controller or replan after a new observation). Measure cost/return, regret, falls/constraint violations, intervention rate and control smoothness.

Ablate architecture, uncertainty-only vs decision-aware features, action-ranking margin, ID/OOD, prediction/MPC horizon and risk threshold. Use repeated seeds and confidence intervals where feasible.

**Deliverables:** final tables/plots, ablations, failure analysis and reproducible configs.
**Exit gate:** show whether intervention improves outcomes at explicit task-performance/intervention cost.

## Phase 11 — Conditional sim-to-real evaluation
Only if physical Go2 access or suitable real-robot data exists:
1. Record real sensor/action conventions and align observations/actions.
2. Evaluate open-loop prediction transfer on observed real trajectories.
3. Evaluate risk-estimator transfer only with defensible labels/ground truth.
4. Real counterfactual regret or closed-loop safety requires controlled interventions or another valid counterfactual design.
5. Keep simulation robustness, real-data prediction transfer and physical closed-loop utility as separate claims.

If no hardware/data is available, mark this phase not conducted; do not imply sim-to-real validation.

## Compute and scope rules
- Smoke-test before parallelization; profile the actual Kaggle GPU and verify CUDA/Warp compatibility.
- Keep data, validation and EDA CPU-compatible where possible.
- Begin proprioception-first; RGB/depth is an extension, not a prerequisite for the first reliable action-conditioned pipeline.
- Scale episodes based on coverage, learning curves and metric uncertainty, not a round number.
- Keep pilot, model-selection, ID test and OOD test strictly separate.
- Passing software tests does not prove simulator validity or a successful research result.
