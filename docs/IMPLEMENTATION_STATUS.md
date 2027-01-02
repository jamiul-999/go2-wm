# Implementation status and evidence

## Pipeline hardening revision (branch `codex/kaggle-full-research-pipeline`)

This revision is source implementation only until the validation commands and
Kaggle stages listed in the final handoff have actually run. The starting tree
was clean at `2279d3caa53ed812349fc25a8c11e5e4a504ce34`; no existing data,
checkpoints, experiment outputs, or prior branch refs are intentionally
replaced.

Implemented in the working revision:

- Explicit `requires_visual_context` dispatch is true only for depth-only
  visual JEPA and RGB-D JEPA. Presence of `predict_with_hidden` no longer
  routes numeric predictors through the visual path.
- Research collection enables RGB and depth. RGB-D episode validation and the
  research audit check required arrays, geometry, finite metric depth,
  validity masks, finite monotonic timestamps, synchronization, episode end
  markers, and controller/simulator provenance. Depth-only remains supported.
- Collection resume binds each episode to a canonical fingerprint of its
  declared simulator/controller/camera/randomization/collection spec and
  rejects conflicting IDs.
- Split validation rejects duplicate/unknown IDs, overlap, uncovered episodes,
  unknown split names, and OOD profiles outside `test_ood` when shard metadata
  is supplied.
- Decision JSONL rows bind observation, candidates, replay context, and source
  provenance into a fingerprint. Oracle output checks those fingerprints,
  rejects malformed/stale/conflicting records, flushes each row, and recovers
  only an unterminated output tail.
- A common-candidate scoring API is separate from model-specific CEM. Risk
  reports include Brier score, log loss, ECE, AUROC/AUPRC, reliability bins,
  risk-coverage, per-profile metrics, and episode-level bootstrap intervals.
- Offline uncertainty-triggered and decision-risk-triggered fallback are
  documented as using the same fallback planner. Closed-loop summaries expose
  wall-clock cost and intervention rate.
- Added a fresh-session staged Kaggle notebook with the 320 ID + 180 OOD target,
  pinned provenance checks, storage estimate, RGB-D smoke checks, safe resume,
  explicit expensive-stage opt-ins, common-candidate evaluation, replay-label
  caveats, risk/closed-loop stages, Task-0 representation-only scope, and
  run-manifest generation.

Validation evidence is separated by revision. GitHub Actions run `53274483333`
for PR #4 at pre-review-fix commit `d99d379d0a93b80368b030342273a92896c4bfe9`
completed successfully with the 87-test suite. The earlier run `52081387832`
at `0b0d009670f22f389091a64f6c4155d521c9bf5e` was a distinct 77-test result;
it is not the validation count for this pipeline revision. The subsequent
notebook execution-order fix has its own local validation: 89 pytest tests
passed, changed-file Ruff passed, compileall and shell syntax passed, and all
notebook cells parsed with no Ruff F821 undefined names. A new PR CI result for
that fix is pending until it is pushed.

Not established by source implementation or CI: a successful Kaggle session,
camera integration, collected full dataset, trained research checkpoint,
simulator replay fidelity, physical Go2 result, Task-0 decoding, or closed-loop
benefit. Do not present any such result until it is measured and its artifacts
are recorded.

**Branch:** `codex/kaggle-full-research-pipeline` (review fix based on PR #4)
**Audit date:** 2027-01-02
**Simulator contract:** Unitree checkout commit `9a8e1313c762e7f21ca9543950c8323a7d24e230`  
**Evidence boundary:** Repository source, prior user-provided Kaggle logs, and the distinct CI runs recorded above. The changes in this revision have not been executed inside the user's Kaggle runtime; CI is not Mjlab integration evidence.

## Implemented in this revision

The collector implementation in the latest branch revision is the resumable adapter-driven implementation; an earlier incomplete collector draft was superseded before the current validation run.

| Area | Code now present | Verification boundary |
|---|---|---|
| Pinned simulator collection | Concrete `PinnedGo2MjlabAdapter` using the pinned task registry, Go2 twist term, actor observation, PPO runner, and foot-contact sensor. Checks simulator commit and records checkpoint hash/package versions. | Requires Kaggle/Mjlab integration run. |
| High-level action contract | HDF5 `actions` are the 3-D twist commands. The clipped PPO motor output and raw policy output are stored in separate arrays. The 44-D model state excludes the embedded command slots from the 47-D actor observation. | Pure schema behavior is unit-testable; simulator values still need runtime verification. |
| Physical state capture | Per-transition joint position/velocity, base pose/velocity, foot contact state/force, foot air/contact timing, foot site pose/velocity, IMU acceleration/gyro, and simulator timestamps. | Verify values, units, frames and sensor naming against the running pinned environment. |
| Camera stream | Opt-in body-mounted Mjlab camera with 64×64 default RGB/depth, asynchronous timestamps, zero-coded invalid depth and `depth_valid` mask. Capture every configurable number of control steps. | Camera-enabled GPU/Mjlab smoke episode is still required; no camera dataset has been generated. |
| Planner sensor corruption | Deterministic seeded noise, up to 100 steps of observation delay, and independent base-angular-velocity/joint-position/joint-velocity dropout for the 44-D planner stream; source timestamps stored and corruption replayed by oracle. | Code and unit-tested stream; real Kaggle rollout/replay still required. It affects high-level planner observations only, not PPO controller inputs. |
| Terrain and disturbance OOD | Opt-in rough terrain generated by the pinned Unitree Go2 rough config while retaining the flat task's 47-D actor contract; opt-in interval body-velocity pushes matching the Unitree event API. Both replay through oracle context. | Code added; verify terrain generation, event execution and PPO stability on Kaggle before using these records. |
| Domain randomization | Nominal/train/low-friction/COM-shift plus physically consistent all-body mass/inertia scaling and actuator PD-gain/effort scaling; separate `ood_mass_scale` and `ood_actuator_shift` profiles. | Randomized values are recorded from model arrays; validate sampled values and controller stability on Kaggle. |
| Batch collection | CLI, deterministic high-level command schedule, stable per-episode IDs and seeds, HDF5 resume, append-only JSONL manifest. | Large-scale throughput/storage and long-run stability remain unmeasured. |
| Crash recovery | HDF5 episode staging group is moved to its stable ID only after arrays and metadata flush. Interrupted pending groups are ignored by readers and reported by validation. Missing manifest rows are reconstructed from committed HDF5 metadata on resume. | Filesystem/process-interruption experiment remains to be run. |
| Episode split | OOD split membership can be inferred from `ood_*` collection-profile metadata; episode-level leakage validation remains. | Validate resulting counts and domains before training. |
| Matched model evaluation | Common evaluation harness runs MLP, Gaussian ensemble, and numeric JEPA on identical held-out episodes and logged command sequences; reports one-step errors, feature-group errors, autoregressive open-loop state/reward errors, and checkpoint hashes. | Needs fresh training checkpoints and a real research shard. |
| Risk estimator | Pre-decision logistic risk model plus validation-selected single-feature baselines for uncertainty-only and decision-margin-only, with raw-score AUROC/AUPRC and classification/error-rate comparisons. | Must validate calibration and discrimination on complete held-out oracle sets. |
| Risk-aware MPC | Risk-gated closed-loop CEM reruns the optimizer with a non-negative uncertainty penalty when validation-thresholded risk probability is high; records probabilities and intervention rate. | Unit tests/fake-adapter checks are not a simulator experiment. |
| Closed-loop runner | CLI to run standard or risk-aware CEM through the pinned simulator adapter, with hashed model/controller provenance and immutable output files. | Run on Kaggle, compare paired seeds, and inspect simulator stability. |
| Candidate generation | Offline decision generation now defaults to final-population CEM candidates; uniform random candidates remain an explicit diagnostic option. Oracle replay evaluates the exact candidate population used to define finite-set regret. | Regenerate versioned decision files; old pilot random candidate files remain unchanged. |
| Depth JEPA | Separate action-conditioned depth JEPA encoder/fusion/predictor/physical-state decoder; causal asynchronous frame alignment; latent rollout integrated with CEM/MPC; matched evaluation supports optional visual checkpoint. MC-dropout provides an uncalibrated predictive-spread proxy for risk-aware planning. | Requires depth-enabled collection, visual JEPA training, calibration and a live simulator test. No trained depth JEPA checkpoint is claimed. |
| RGB-D JEPA | Added RGB and metric-depth/validity encoders with camera-time causal selection and configurable synchronization tolerance. Preserves EMA target encoding, action-conditioned latent prediction, state/reward probes, latent-only rollout, and separate `rgbd_jepa` checkpoint type. Existing depth-only checkpoint loading remains on the unchanged `visual_jepa` path. | Implemented and unit-tested; the pre-review-fix PR #4 GitHub Actions suite passed 87 tests (run `53274483333`). The earlier 77-test run was at commit `0b0d009670f22f389091a64f6c4155d521c9bf5e`. No camera-enabled Mjlab run, GPU training run, or experimental result is claimed. |
| RGB-D planner and matched evaluation | New `rgbd_jepa` predictor encodes current RGB-D context and reuses CEM/MPC latent prediction; existing matched evaluator accepts the checkpoint and uses identical simulator episodes/actions. | Code implemented; synthetic CEM and matched fixtures added. No live Mjlab inference is integration-tested. |
| Real RGB-D import | LeRobot v3 exporter for `nullPointerExcept1on/realworld_go2_task0` writes one predecoded RGB-D NPZ per physical episode; separate HDF5 importer preserves source IDs, timestamps, camera/depth metadata, licenses, provenance, SHA-256 values and measured-velocity semantics. It does not construct `obs` or command `actions`. | Code implemented; synthetic importer/evaluator tests added. Hugging Face video decoding and the dataset itself have not been run in Kaggle. |
| Real RGB-D representation comparison | Frozen RGB-D encoder is applied to matched simulation test-ID/test-OOD and physical image frames using common preprocessing. Reports feature mean/std distances and RBF MMD, source metadata and hashes separately from action-conditioned model metrics. | Code implemented; synthetic fixtures added. No real-data representation result is claimed. |
| Storage profiler | HDF5 bytes by modality, transition/episode counts, frame shapes, profile/role counts, and linear storage extrapolation to target episode/step counts. | It is a storage estimate only; collection throughput must be measured empirically. |
| Artifact preservation | Model checkpoints, evaluation reports, candidate files, split manifests, MPC reports, and oracle attachments refuse overwrite. Oracle JSONL remains append/resume by unique decision ID. | Use new versioned paths for each run. |

## Existing evidence to preserve

- Phase 1 PPO checkpoint and rollout artifacts.
- Phase 3 10-episode / 10,000-transition pilot data.
- Planning-compatible 44-D state, 3-D high-level action, and 45-D state-delta-plus-reward target.
- Existing deterministic, Gaussian ensemble, and numeric JEPA pilot checkpoints.
- Existing frozen pilot split, candidate JSONL files, oracle outputs, metrics and diagnostics.
- The user-reported ID oracle replay: the zero-prefix smoke plus nine nonzero-prefix decision points (timesteps 100–900), 16 candidates each, with maximum replay-state error 0.0. The ten ID oracle rows still need to be merged and coverage-audited if that has not already been done.

These pilot assets are not replaced by the new research shard.

## Important scientific limitations

1. **Visual modality:** The stock Go2 task has no XML camera, but the project adapter can append an opt-in Mjlab CameraSensor. This code is not yet verified by an actual camera-enabled Kaggle rollout. No depth/RGB training data currently exists.
2. **JEPA modalities:** The existing proprioceptive JEPA remains numeric. Depth-only and RGB-D visual JEPA are separate checkpoint types and still need camera-enabled simulation training/evaluation.
3. **Finite-set regret:** Oracle regret is relative to the sampled candidate set, not a global optimum.
4. **Ensemble vs. deterministic:** The pilot metrics previously recorded show the deterministic MLP currently has lower state RMSE than the Gaussian ensemble. Do not claim the ensemble is superior without new matched results.
5. **Risk calibration:** The pre-decision classifier is a compact logistic baseline. Its probability threshold and regret tolerance are validation-selected; probabilities are not guaranteed calibrated under a shifted runtime candidate distribution.
6. **OOD scope:** Code now covers friction, COM, all-body mass/inertia scaling, actuator PD/effort variation, planner observation noise/delay, joint-position/base-angular-velocity dropout, generated rough terrain, and interval body-velocity pushes. All new conditions still need Kaggle execution and paired evaluation.
7. **Hardware:** Physical Go2 collection, real-world counterfactual regret, sim-to-real validation, and hardware deployment are unavailable until a robot and safety protocol exist.
8. **Real RGB-D action semantics:** The public `realworld_go2_task0` dataset describes its `action` as measured body velocity from a remote-controlled recording, not synchronized command input. The 7-D state is not the 44-D simulator actor observation or 30-D Phase 11 feature schema. The RGB-D adapter keeps measured velocity separate and the new real evaluation is representation-only.
9. **Real RGB-D decoding:** The exporter uses LeRobot's video reader and records the resolved dataset revision and metadata. The output NPZ/HDF5 pipeline is unit-testable without downloading the dataset, but decoding the public videos still needs a Kaggle run with compatible LeRobot/FFmpeg dependencies.
10. **RGB-D preprocessing:** RGB values are converted to `[0,1]`; depth is expected in meters and clamped to the configured 5 m model range. Camera intrinsics, color-space calibration and cross-camera extrinsic correction are not estimated. The real comparison is a feature-distribution diagnostic, not physical accuracy or task-transfer evidence.

## Extension verification labels

| Capability | Status |
|---|---|
| RGB-D model, CLI, causal synchronization, separate checkpoint type, and CEM/matched integration | Implemented; CEM and matched paths unit-tested |
| RGB-D synthetic HDF5 fixtures, legacy depth-checkpoint loading, CEM predictor, matched simulation evaluation, and real representation comparison | Unit-tested in GitHub Actions: full suite 77 passed; Ruff passed on changed Python files; compileall, shell syntax, and both notebook code-cell syntax checks passed. This is not simulator integration evidence. |
| Mjlab camera collection and RGB-D CEM execution | Not integration-tested |
| GPU JEPA training, public real-data video decode, and representation comparison on physical records | Not experimentally validated |
| Real-world action-conditioned dynamics/planning/regret | Not supported by this dataset and not claimed |

The added tests use synthetic arrays and HDF5 only. They do not count as empirical Go2 results. Ruff was scoped to the changed Python files; repository-wide Ruff still reports pre-existing diagnostics in unrelated files.

## RGB-D Kaggle commands

Start from the existing pinned Kaggle environment and camera-enabled research shard. Keep all outputs in a new run directory:

~~~bash
cd /kaggle/working/go2-wm
python -m pip install -e ".[model]" --no-deps
export SIM_SHARD=/kaggle/input/go2-rgbd/research_rgbd.h5
export SPLIT=/kaggle/input/go2-rgbd/splits.json
export RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
export OUT="/kaggle/working/go2wm_rgbd_${RUN_ID}"
mkdir "$OUT"
go2wm-train-rgbd-jepa --shard "$SIM_SHARD" --split "$SPLIT" \
  --output "$OUT/rgbd_jepa.pt" --epochs 80 --batch-size 64 --latent 128 \
  --seed 20261227 --sync-tolerance 0.051 --report "$OUT/train.json"
go2wm-eval-rgbd-jepa --shard "$SIM_SHARD" --checkpoint "$OUT/rgbd_jepa.pt" \
  --split-name test_id --output "$OUT/matched_test_id.json"
~~~

The full matched report additionally takes existing `--mlp`, `--ensemble` and `--jepa` checkpoints plus `--rgbd-jepa "$OUT/rgbd_jepa.pt"`. For real RGB-D, first run `go2wm-export-real-rgbd --repo-id nullPointerExcept1on/realworld_go2_task0 --output-dir "$OUT/decoded_real_rgbd"`, then pass every emitted `episode_*.npz` via repeated `--input` arguments to `go2wm-import-real-rgbd`, and run `go2wm-evaluate-real-rgbd --sim-shard "$SIM_SHARD" --split "$SPLIT" --real-shard "$OUT/real_go2_rgbd.h5" --checkpoint "$OUT/rgbd_jepa.pt" --output "$OUT/real_representation_distribution.json"`. Full commands and the optional existing-baseline matched invocation are in the README and notebook.

## Immediate Kaggle validation and experiment sequence

1. Confirm Kaggle working files survived the session restart. Verify repository branch/head, Unitree commit, PPO checkpoint hash, and Python/Torch/CUDA versions before installing anything.
2. Install this repository editable with `--no-deps`; do not reinstall or upgrade the simulator stack.
3. Run `phase4_collect_research_scale.sh smoke`: two randomized ID episodes plus one episode for each of the nine OOD profiles, all with 64×64 depth.
4. Validate HDF5 shapes/timestamps, IMU/contact fields, realized randomization, rough terrain, pushes and PPO stability.
5. Profile smoke storage/throughput. Do not start full collection if the camera or any required profile fails.
6. After smoke passes, run `phase4_collect_research_scale.sh full`. Default target: 320 ID + 180 OOD = 500 episodes. Fixed seed ranges enable resume after Kaggle restarts.
7. Validate/profile/EDA the complete shard and create one immutable episode split. Expected counts: 224 train, 48 validation, 48 test-ID and 180 test-OOD.
8. Train MLP, Gaussian ensemble, numeric JEPA, depth-only JEPA, and RGB-D JEPA with fresh research checkpoint paths when each modality is available.
9. Evaluate all available models (MLP, Gaussian ensemble, numeric JEPA, depth JEPA and RGB-D JEPA) on identical test-ID and test-OOD episodes/action sequences; preserve metrics and checkpoint hashes.
10. Only after model results are reviewed, generate matched CEM candidate sets, run simulator-oracle labels, train architecture-specific risk models and compare standard/risk-aware MPC.

## What this repository revision does not claim

No 500–1,000 episode research dataset has yet been generated. No new GPU training, full oracle sweep, full CEM experiment, camera capture, visual JEPA training, real Go2 run, or sim-to-real result is claimed. The branch has passing CI, but Kaggle simulator integration remains pending. Those require executing the new pipeline in the pinned Kaggle environment and recording its outputs.


