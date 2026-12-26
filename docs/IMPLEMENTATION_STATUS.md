# Implementation status and evidence

**Branch:** `codex/research-proposal-alignment`  
**Audit date:** 2026-12-27  
**Simulator contract:** Unitree checkout commit `9a8e1313c762e7f21ca9543950c8323a7d24e230`  
**Evidence boundary:** Repository source and prior user-provided Kaggle logs. The changes in this revision have not yet been executed inside the user's Kaggle runtime. CI status must be read from the commit's GitHub Actions result; a green unit-test workflow is not Mjlab integration evidence.

## Implemented in this revision

The collector implementation in the latest branch revision is the resumable adapter-driven implementation; an earlier incomplete collector draft was superseded before the current validation run.

| Area | Code now present | Verification boundary |
|---|---|---|
| Pinned simulator collection | Concrete `PinnedGo2MjlabAdapter` using the pinned task registry, Go2 twist term, actor observation, PPO runner, and foot-contact sensor. Checks simulator commit and records checkpoint hash/package versions. | Requires Kaggle/Mjlab integration run. |
| High-level action contract | HDF5 `actions` are the 3-D twist commands. The clipped PPO motor output and raw policy output are stored in separate arrays. The 44-D model state excludes the embedded command slots from the 47-D actor observation. | Pure schema behavior is unit-testable; simulator values still need runtime verification. |
| Physical state capture | Per-transition joint position/velocity, base pose/velocity, foot contact state/force, foot air/contact timing, foot site pose/velocity, IMU acceleration/gyro, and simulator timestamps. | Verify values, units, frames and sensor naming against the running pinned environment. |
| Camera stream | Opt-in body-mounted Mjlab camera with 64×64 default RGB/depth, asynchronous timestamps, zero-coded invalid depth and `depth_valid` mask. Capture every configurable number of control steps. | Camera-enabled GPU/Mjlab smoke episode is still required; no camera dataset has been generated. |
| Planner sensor corruption | Deterministic seeded noise, up to 100 steps of observation delay, and independent base-angular-velocity/joint-position/joint-velocity dropout for the 44-D planner stream; source timestamps stored and corruption replayed by oracle. | Code and unit-tested stream; real Kaggle rollout/replay still required. It affects high-level planner observations only, not PPO controller inputs. |
| Domain randomization | Nominal/train/low-friction/COM-shift plus physically consistent all-body mass/inertia scaling and actuator PD-gain/effort scaling; separate `ood_mass_scale` and `ood_actuator_shift` profiles. | Randomized values are recorded from model arrays; validate sampled values and controller stability on Kaggle. |
| Batch collection | CLI, deterministic high-level command schedule, stable per-episode IDs and seeds, HDF5 resume, append-only JSONL manifest. | Large-scale throughput/storage and long-run stability remain unmeasured. |
| Crash recovery | HDF5 episode staging group is moved to its stable ID only after arrays and metadata flush. Interrupted pending groups are ignored by readers and reported by validation. Missing manifest rows are reconstructed from committed HDF5 metadata on resume. | Filesystem/process-interruption experiment remains to be run. |
| Episode split | OOD split membership can be inferred from `ood_*` collection-profile metadata; episode-level leakage validation remains. | Validate resulting counts and domains before training. |
| Matched model evaluation | Common evaluation harness runs MLP, Gaussian ensemble, and numeric JEPA on identical held-out episodes and logged command sequences; reports one-step errors, feature-group errors, autoregressive open-loop state/reward errors, and checkpoint hashes. | Needs fresh training checkpoints and a real research shard. |
| Risk estimator | Pre-decision logistic risk model plus validation-selected single-feature baselines for uncertainty-only and decision-margin-only, with raw-score AUROC/AUPRC and classification/error-rate comparisons. | Must validate calibration and discrimination on complete held-out oracle sets. |
| Risk-aware MPC | Risk-gated closed-loop CEM reruns the optimizer with a non-negative uncertainty penalty when validation-thresholded risk probability is high; records probabilities and intervention rate. | Unit tests/fake-adapter checks are not a simulator experiment. |
| Closed-loop runner | CLI to run standard or risk-aware CEM through the pinned simulator adapter, with hashed model/controller provenance and immutable output files. | Run on Kaggle, compare paired seeds, and inspect simulator stability. |
| Candidate generation | Offline decision generation now defaults to final-population CEM candidates; uniform random candidates remain an explicit diagnostic option. Oracle replay evaluates the exact candidate population used to define finite-set regret. | Regenerate versioned decision files; old pilot random candidate files remain unchanged. |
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
2. **JEPA:** Current implementation is a numeric/proprioceptive action-conditioned JEPA-style model, not a visual JEPA.
3. **Finite-set regret:** Oracle regret is relative to the sampled candidate set, not a global optimum.
4. **Ensemble vs. deterministic:** The pilot metrics previously recorded show the deterministic MLP currently has lower state RMSE than the Gaussian ensemble. Do not claim the ensemble is superior without new matched results.
5. **Risk calibration:** The pre-decision classifier is a compact logistic baseline. Its probability threshold and regret tolerance are validation-selected; probabilities are not guaranteed calibrated under a shifted runtime candidate distribution.
6. **OOD scope:** Code now covers friction, COM, all-body mass/inertia scaling, actuator PD/effort variation, planner observation noise/delay, and joint/base-angular-velocity dropout profiles. Terrain variation and physical push disturbances remain unimplemented; all new conditions still need Kaggle execution and paired evaluation.
7. **Hardware:** Physical Go2 collection, real-world counterfactual regret, sim-to-real validation, and hardware deployment are unavailable until a robot and safety protocol exist.

## Immediate Kaggle validation sequence

1. Switch to this branch without discarding Kaggle-local changes; verify exact Unitree commit and PPO checkpoint hash.
2. Install the repository editable with `--no-deps`; do not reinstall the simulator stack.
3. Run 2–3 episodes with proprioception only, then 2–3 with --camera-depth --camera-size 64 --camera-interval 5. Verify HDF5 camera shapes, asynchronous timestamps, depth validity, IMU/contact fields, camera render path, and no unexplained frame drops.
4. Smoke-test ood_mass_scale and ood_actuator_shift independently; confirm domain_randomization_realized contains body masses/inertias and actuator gains/effort ranges.
4. Run the collection CLI again with identical IDs to confirm resume skips committed episodes. Simulate a missing manifest row and confirm it is repaired.
5. Measure transitions/second, storage/episode, and failure rate before scaling toward hundreds of episodes.
6. Collect randomized ID and explicit OOD profiles into the new research shard; infer and freeze the OOD episode split.
7. Train all three models using new checkpoint names and run matched evaluation.
8. Generate candidate sets and oracle labels per model/split; verify complete coverage and every replay diagnostic.
9. Train/evaluate the risk estimator, then compare standard and risk-aware CEM with paired seeds on ID and OOD.
10. Only after the above is stable, expand to sensor/actuator randomization and modality ablations.

## What this repository revision does not claim

No 500–1,000 episode research dataset was generated by this code-editing task. No new GPU training, full oracle sweep, full CEM experiment, camera capture, real Go2 run, or sim-to-real result is claimed. Those require executing the new pipeline in the pinned Kaggle environment and recording its outputs.
