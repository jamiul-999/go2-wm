# Master implementation plan

## Research objective

**When Should a World Model Be Trusted? — Decision-Aware Error Recognition for Model-Based RL Planning**

The target claim is that pre-decision model diagnostics can identify candidate-ranking errors that cause finite-candidate simulator regret, and that risk-aware replanning/intervention can reduce realized simulator cost without unacceptable performance or compute penalties.

This plan supersedes neither the frozen pilot protocol nor existing artifact manifests. It sequences work against the current repository and keeps experimental execution distinct from code readiness.

## Non-negotiable invariants

- Keep Unitree Go2, the existing PPO low-level policy, and the currently pinned Unitree MuJoCo/Mjlab environment.
- Never rewrite or delete existing checkpoints, rollouts, HDF5 shards, oracle JSONL, split manifests or reports. New runs use new output paths.
- High-level planner commands (body-frame twist, 3-D) are the model actions; PPO actuator outputs (currently 12-D) remain separate audit/control fields.
- Model observations and privileged simulator ground truth remain separate. No ground-truth, future residual, counterfactual cost or regret leakage into pre-decision estimators.
- Split by complete episode. Freeze ID/OOD membership before model selection.
- Use validation only for epsilon, model selection, calibration and intervention thresholds. Touch test-ID/OOD once for final reporting.
- A finite candidate oracle is optimal only within the evaluated candidate set.
- Simulator software tests do not establish simulator validity, real-robot accuracy or physical safety.
- Prefer CPU-sized fixtures for CI; run full simulator/model experiments on compatible free Kaggle/Colab GPUs.

## Sixteen implementation phases

| Phase | Scope and exit gate |
|---|---|
| 1 | **Simulator and PPO provenance.** Pin simulator commit, task config, checkpoint hash, package versions and control timing. Existing Kaggle notebook/recorder are the starting point. Exit: reproducible checkpoint-backed Go2 rollout inspected. |
| 2 | **Simulator characterization.** Export robot, actuator, contact, sensor, terrain and randomization configuration; document unknown physical assumptions. Exit: resolved config and characterization report. |
| 3 | **Pilot protocol and synchronized transition contract.** Freeze command/action semantics, state fields, reward, timestamps, terminal observations, episode metadata and splits. Exit: validated pilot shard and protocol. |
| 4 | **Scalable dataset collection.** Code: resumable multi-episode batching, unique IDs, per-episode seeds, predeclared domain randomization and HDF5 storage profiling. Configurable 500–1,000 episode target. Exit: Kaggle interruption/resume experiment and measured throughput/storage before scaling. |
| 5 | **Dataset quality, multimodality and OOD.** Version schema; validate state/action/reward/IMU/contact/command alignment; add optional pinned Mjlab camera capture and asynchronous RGB/depth streams; produce ID/OOD EDA and episode-level splits. RGB-D JEPA and causal pairing code now exist. Exit still requires schema-valid camera-enabled Kaggle data, synchronization review and no split leakage. |
| 6 | **Deterministic baseline.** Train action-conditioned state-delta/reward MLP with train-only normalization and validation checkpoint selection. Exit: held-out one-step and multi-step metrics. |
| 7 | **Probabilistic ensemble.** Independent episode-bootstrap Gaussian members; expose within-member predictive variance and between-member disagreement separately. Exit: matched held-out metrics and calibration diagnostics. |
| 8 | **Action-conditioned JEPA.** Numeric and depth JEPA exist; RGB-D encoder now adds RGB with metric depth and validity. Online/EMA target encoders, action-conditioned future latent predictor, physical-state and reward probes remain. Exit: reproducible training/evaluation on a verified camera-enabled shard. |
| 9 | **Matched prediction evaluation.** Same held-out initial states/action sequences for deterministic, ensemble, numeric JEPA and optional RGB-D JEPA; state/reward errors and multi-step horizons. A separate physical RGB-D representation-distribution diagnostic is implemented and must not be reported as dynamics transfer. Exit: auditable Kaggle comparison and separately sourced real image report. |
| 10 | **Planning data and candidate protocol.** Freeze cost, candidate generator, horizon, constraints, replanning interval and compute budget. Distinguish offline candidate scoring from actual receding-horizon MPC. Exit: deterministic candidate fixtures and config. |
| 11 | **Counterfactual simulator oracle.** Reconstruct each source state from reset plus recorded command prefix; replay all candidates from identical state; log per-candidate reconstruction errors, termination, costs, seeds and provenance. Validate nonzero-prefix cases before batch labels. Exit: replay gate and complete oracle coverage. |
| 12 | **Regret labels and epsilon.** Compute selected-candidate simulator cost minus best tested-candidate cost separately for each planner. Select epsilon from validation regret only; retain continuous regret and label provenance. Exit: no train/test leakage and complete coverage audit. |
| 13 | **Pre-decision risk estimation.** Inputs limited to pre-action uncertainty, candidate ranking margin, predicted constraint proximity and state features. Add AUROC/AUPRC, Brier, reliability bins, FPR/FNR and ID/OOD reports. Exit: validated feature audit and calibrated test report. |
| 14 | **Closed-loop CEM-MPC.** Generate action-sequence populations, score by learned models, update elites/distribution, execute first action segment in MuJoCo, reobserve and replan. Use comparable candidate count/horizon/inference budget. Exit: actual sequential simulator episodes, not merely offline candidate scoring. |
| 15 | **Risk-aware MPC, robustness and ablations.** Code: risk estimator baselines, closed-loop CEM runner, friction/COM/mass/actuator/rough-terrain/push OOD profiles and planner sensor noise/delay/dropout. RGB-D CEM inference is now wired through the existing predictor. Still required: Mjlab execution, camera-conditioned rollout, modality ablations and paired statistics. Exit: repeated paired experiments and uncertainty intervals. |
| 16 | **Real-data ingestion and sim-to-real boundary.** Existing QuadSLAM 30-D state-only path remains. A distinct LeRobot RGB-D importer and representation-only evaluator preserve camera provenance and measured-velocity semantics. Do not synthesize 44-D state or use measured velocity as command. Do not claim real counterfactual regret from passive logs. Exit: data-specific QC and explicitly bounded reports. |

## Immediate engineering milestones

### M0 — Audit and oracle correctness
1. Preserve PR #1 and branch from its head.
2. Publish this plan and evidence-based status matrix.
3. Fix adapter configuration conversion with dataclasses.asdict where applicable.
4. Keep environment construction/reset and env.step outside inference_mode; clone policy output before stepping.
5. Add simulator-independent tests for replay prefix invariants and oracle JSONL append/resume/coverage behavior.
6. On Kaggle, execute reset-prefix replay for at least one timestep-zero and multiple nonzero-prefix decisions. Record exact simulator commit, checkpoint hash, source and candidate replay errors. No full oracle labels until this gate passes.

### M1 — Oracle labels and decision data
1. Preserve existing pilot shard, 10 NPZ rollout sources, split and model checkpoints.
2. Generate separate decision files for train/validation/test-ID/test-OOD for each planner model.
3. Run oracle in resumable bounded ranges; retain diagnostics for every candidate.
4. Reject duplicate, missing, extra, non-finite or replay-mismatched records.
5. Choose epsilon from validation regret only; store selection method/value in checkpoint/report.
6. Train risk estimator on train decisions; tune threshold/calibration on validation; evaluate test-ID and test-OOD separately.

### M2 — Generalized data collection
1. Introduce explicit schema version and modality metadata without breaking schema 1.0 readers.
2. Add append-only resumable manifest/collector with unique episode IDs and per-episode config/seed.
3. Validate optional IMU, contacts, camera frames, per-stream timestamps and episode termination.
4. Add throughput/storage estimator; 500–1,000 episodes remains a configurable target, not a promise.

### M3 — Model comparability
1. Add a shared dataset/action-sequence evaluation interface.
2. Keep deterministic baseline as reference.
3. Retain separate aleatoric/epistemic outputs for ensemble.
4. Retain JEPA latent prediction plus state/reward probes; no pixel reconstruction requirement.
5. RGB-D implementation now exists. Run it only after RGB/depth are truly collected, metric depth is verified and camera synchronization is reviewed.

### M4 — Actual MPC and interventions
1. Implement CEM candidate sequence optimization.
2. Execute only the first action segment, then observe and replan in MuJoCo.
3. Implement standard and risk-aware variants with a common compute budget.
4. Keep offline finite-candidate intervention reports clearly labeled as offline.

### M5 — Robustness and transfer
1. Define OOD ranges before test collection.
2. Add paired-seed friction, mass, actuator, sensor and disturbance suites.
3. Add modality ablations and compute reporting.
4. Validate real-data schema/action availability before transfer claims.

## Experiment execution environment

- Repository unit tests and schema tests: CPU.
- Training, ensemble, JEPA, simulator oracle and closed-loop MPC: Kaggle/Colab GPU with the exact compatible upstream Unitree checkout; CPU fallback only for tiny synthetic fixtures.
- No local/cloud GPU is assumed.
- Never change pinned MuJoCo/Mjlab dependencies to make an unrelated test pass.

## Required evidence per milestone

Record commit SHA, exact commands, dependency/runtime versions, seed, input artifact hashes, output paths, test output and unresolved limitations. Use a new output directory for every experiment; never overwrite a previous run. Mark each capability separately as implemented, unit-tested, integration-tested, experimentally validated or unavailable.

