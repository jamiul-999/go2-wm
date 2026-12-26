# Implementation status and evidence

**Audit base:** `68b244f1e3c44117d057af7ffa074503c89ebcf8` (working branch `codex/phase4-postphase8-alignment`).
**Alignment branch:** `codex/research-proposal-alignment`.
**Audit date:** 2026-12-27.
**Evidence basis:** repository tree, README, phase plans/runbook, schemas, source files, tests and open PR #1. No Kaggle simulator was available to this audit; no new GPU or physical experiments are claimed.

## Status vocabulary

- **Implemented:** source/config/docs exist.
- **Unit-tested:** automated tests cover the behavior.
- **Integration-tested:** tested against the real dependent runtime.
- **Experimentally validated:** a recorded experiment with inspected artifacts supports the claim.
- **Unavailable:** depends on data/hardware/runtime not currently evidenced.

A code path may be implemented without being tested or scientifically validated.

## Sixteen-phase audit

| Phase | Current evidence | Status | Gap / next action |
|---|---|---|---|
| 1 Simulator/PPO | Kaggle notebook, phase1 recorder, PPO checkpoint-backed rollout schema and provenance manifest. Recorder now confines inference mode to policy forward, clones action after leaving inference mode, steps simulator outside inference mode, and refuses to overwrite an existing rollout NPZ/manifest. README explicitly says completion depends on inspected Kaggle run. | Implemented; experimental status unverified | Inspect actual checkpoint, run logs and rollout in Kaggle; verify pinned commit/hash. The recorder's runtime change is compile/CI pending. |
| 2 Characterization | `phase2_characterize.py`, config exporter, Go2 integration docs and runbook. | Implemented; execution unverified | Export resolved runtime config and inspect physical/simulator parameter inventory. |
| 3 Pilot protocol | Phase 3 collection script, NPZ schema, conversion and HDF5 episode writer. | Implemented; pilot artifacts referenced by handoff but not independently inspected here | Verify all 10 NPZ manifests, transition alignment, seed and metadata. |
| 4 Large-scale collection | Added simulator-independent resumable batch orchestration with stable episode IDs, duplicate rejection, skip-existing behavior and append-only JSONL manifest; existing one-episode recorder remains intact. | Partial; fake-adapter tests added, CI pending | No pinned-Mjlab batch adapter, interruption/restart experiment, throughput/storage profile or demonstrated 500–1,000 episode run. HDF5 is the source of truth if a process stops after an episode write but before its manifest append. |
| 5 Multimodal/OOD dataset | Added backward-compatible schema 1.1 typed asynchronous IMU, RGB, depth and contact streams with independent timestamp arrays and strict alignment/monotonicity checks. | Schema implemented; unit tests added | Actual streams still depend on configured sensors; current task does not configure RGB/depth camera sensor; pinned Mjlab capture and OOD parameter application remain unverified. |
| 6 Deterministic baseline | `dynamics.py` trains state-delta + reward MLP, train-only normalization and validation selection; one/multi-step evaluator. | Implemented; tests/execution not evidenced in this audit | Run CPU fixture tests and compare metrics on frozen ID/OOD splits. |
| 7 Probabilistic ensemble | `ensemble.py` Gaussian MLP members with episode bootstrap; returns member predictive variances and ensemble disagreement; interval coverage. | Implemented; experimental results referenced by user but not independently inspected | Preserve aleatoric and epistemic arrays separately in reports; add calibration curves/sharpness and shared-action matched evaluation. |
| 8 JEPA | `jepa.py` online encoder, EMA target encoder, action-conditioned latent predictor, state-delta decoder and reward head. | Implemented numeric JEPA; not multimodal visual JEPA | No image encoder; add only after synchronized RGB/depth exists. Add matched action-sequence and multi-step evaluation. |
| 9 Matched evaluation | Separate deterministic/ensemble/JEPA evaluators and comparison script exist. | Partial | Evaluators do not yet provide a single common identical initial-state/action-sequence harness; visual representation evaluation absent. |
| 10 Planning protocol | `planning.py` generates candidate sequences and open-loop scores model-predicted rewards. | Implemented offline candidate scoring | Not CEM and not closed-loop MPC; no MuJoCo execution/reobserve/replan loop. |
| 11 Simulator oracle | `phase8_mjlab_adapter.py` replays prefixes and each candidate; source/candidate normalized state errors are returned. JSONL runner resumes by decision ID and rejects bad costs/replay errors. | Implemented; integration gate unverified | Adapter previously passed RL config object without dataclass conversion and stepped env inside inference mode. Config/inference fixes are applied in this branch. Nonzero-prefix replay still must run in pinned Kaggle runtime. |
| 12 Regret/epsilon | Finite-set regret can be derived from selected candidate cost and minimum candidate cost; oracle attachment rejects incomplete coverage by default. | Partial | Epsilon is currently supplied as a fixed CLI value; automate/document validation-only selection and store its provenance. Generate separate planner labels for ensemble and JEPA. |
| 13 Risk estimator | `risk.py` now uses pre-decision margin/cost spread/uncertainty and current-state summary features; validation-quantile epsilon by default; validation-selected probability threshold; AUROC/AUPRC, Brier, reliability bins, FPR/FNR and ID/OOD reports. | Implemented; tests added, execution unverified | Predicted constraint proximity remains unavailable until task-specific constraint definitions and state-index mapping are documented; current estimator is a compact logistic baseline, not a calibrated guarantee. |
| 14 Closed-loop CEM-MPC | Added bounded Gaussian CEM sequence optimizer and generic receding-horizon harness that executes one high-level command, reobserves and replans with a shifted warm start. | Implemented; fake-adapter unit tests added | Pinned-Mjlab adapter integration, paired model comparisons and sequential simulator episodes remain unverified. |
| 15 Risk-aware MPC/OOD/ablations | `phase10_intervention.py` compares offline finite-candidate standard, uncertainty and risk fallback. Domain configs include low-friction and COM shift. | Partial | Offline analysis is not closed-loop intervention; no full mass/actuator/sensor/disturbance suite or modality ablations; six requested controller comparisons not all implemented. |
| 16 Real data/sim-to-real | QuadSLAM ROS1 extraction/import and state-only transfer pipeline; docs warn about absent verified command stream. | Software implemented; data/hardware validation unavailable | Verify bag/message provenance and state alignment; no valid real counterfactual regret from passive logs; no physical Go2 deployment evidenced. |

## Specific audit findings

### Existing working assets to preserve
- Phase 1 Kaggle notebook, PPO checkpoint and rollout outputs.
- Phase 3 pilot rollout NPZ files and manifests.
- Planning-compatible 44-D state / 3-D twist / 45-D delta-plus-reward contract.
- Existing split manifest (including the frozen pilot split) and HDF5 shards.
- Deterministic, Gaussian ensemble and numeric JEPA checkpoints.
- Oracle decision JSONL, completed oracle records, diagnostics and evaluation reports.
- PR #1 changes and its open review history.

Do not regenerate or overwrite these artifacts merely to make a clean demo.

### Resumable collection interface in this branch
- Added `collect_batch(...)` around the existing `Go2Adapter` protocol.
- Supports stable episode IDs, per-episode seeds/metadata, caller-defined domain randomization through the adapter factory, skip-existing resume and append-only JSONL provenance.
- Added fake-adapter tests for batch resume and duplicate-ID rejection.

This is a generic orchestration layer, not yet a concrete pinned-Mjlab collector or measured large-scale collection run.

### Risk-estimator corrections in this branch
- Default high-regret epsilon is the validation-regret quantile (90th percentile); a fixed epsilon is explicitly supported for pre-registered protocols.
- Added current-state summary features while retaining only pre-decision inputs.
- Added AUROC, AUPRC, Brier, reliability bins, false-positive and false-negative rates.
- Added tests for expanded feature dimension, oracle-field invariance and risk metrics.

These source and test changes have not yet been executed by CI in this audit.

### Phase 1 recorder safety corrections in this branch
- Applied the same safe inference/step boundary to the Phase 1 recorder: policy forward under inference mode; ordinary cloned action passed to simulator after leaving inference mode.
- Added a fail-closed check against overwriting an existing rollout NPZ or manifest.

### Oracle adapter corrections in this branch
- Convert dataclass RL config with `dataclasses.asdict`; retain fallback handling for dict-like/ordinary objects.
- Restrict `torch.inference_mode()` to policy forward and action clipping.
- Clone the policy action before calling `env.step`.
- Environment creation/reset and simulator stepping remain outside inference mode.

These are source-level fixes only. They have **not** been executed against the pinned Kaggle Mjlab runtime in this audit. A timestep-zero smoke test is insufficient; run at least one nonzero-prefix replay and verify source replay plus every candidate replay error before producing trusted labels.

### Known implementation limitations
- HDF5 schema supports 1.0 and backward-compatible 1.1 typed asynchronous streams; it is not yet a fully dynamic plugin registry.
- Converter uses actor observation with embedded command removed as model state; critic observation is stored as ground-truth audit field. This separation must remain explicit.
- Current Go2 rollout video is not a synchronized RGB/depth sensor dataset.
- JEPA is numeric/proprioceptive and its evaluation currently reports one-step state/reward errors.
- Offline candidate generation remains random shooting; the separate CEM module now provides a sequential receding-horizon API, but no pinned-Mjlab episode has validated it.
- Phase 10 is offline candidate-set intervention, not sequential simulator control.
- Risk classifier currently reports AUROC/Brier/basic classification metrics, but not full AUPRC/reliability/FPR/FNR analysis.
- Real-data code is a conditional state-transfer path; no synchronized action command stream or physical robot experiment is evidenced.
- Risk-aware closed-loop MPC and the full OOD/modality ablation matrix are not yet implemented; the current intervention utility remains offline.

## Test and experiment record

| Check | Result |
|---|---|
| Repository tests at audit base | Not run in the original source-audit environment. GitHub Actions later passed the full workflow on ancestor commit `c2ee064f` (pip install, compileall, shell syntax, notebook-cell compilation and pytest). The subsequent Phase 1/Phase 8 inference-boundary and artifact-overwrite changes are not covered by that completed run; CI for the current head is pending. |
| Oracle adapter import/runtime | Not run; pinned Unitree Mjlab environment unavailable here. |
| Nonzero-prefix replay | Not run; mandatory Kaggle manual gate. |
| GPU training / CEM / risk experiments | Not run in this audit. |
| Real Go2 / physical deployment | Unavailable without robot access and a safety protocol. |

## Manual Kaggle experiments required

1. Restore the exact PPO checkpoint and simulator checkout; verify checkpoint SHA-256 and simulator Git commit against each rollout manifest.
2. Run one oracle decision with prefix length zero and at least two decisions with prefix length greater than zero (preferably substantially greater than one control step).
3. Confirm source replay and all per-candidate replay errors are below the predeclared tolerance; investigate rather than relax tolerance if not.
4. Complete train, validation, test-ID and test-OOD oracle batches with resume enabled; audit exact ID coverage and diagnostics.
5. Run matched ensemble and JEPA candidate scoring/oracle labels separately.
6. Train/evaluate risk model with validation-only epsilon and probability threshold; report ID and OOD metrics.
7. Run GPU training and throughput/storage profile before scaling collection.
8. Only after those pass, run sequential CEM-MPC and risk-aware interventions in MuJoCo.

## Hardware/data-dependent work unavailable here

- Physical Go2 data capture, real-time control, physical closed-loop MPC and hardware safety evaluation.
- Real counterfactual costs/regret for unexecuted actions from passive logs.
- RGB/depth experiments until the selected Go2 task exposes a real synchronized camera stream and camera configuration.
- Full 500–1,000 episode collection and GPU training; these require a compatible Kaggle/Colab session and measured resource budget.

## Reproducible local checks

From repository root with the project installed:

```bash
python -m pip install -e ".[dev,model]"
pytest -q
python -m compileall -q src scripts
ruff check src scripts tests
```

These checks are not reported as passed by this document. Record exact output and environment when run.
