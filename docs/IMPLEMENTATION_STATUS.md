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
| Physical state capture | Per-transition joint position/velocity, base pose/velocity, foot contact state/force, foot site pose/velocity, and current/next simulator timestamps. | Verify shapes and sensor naming against the running pinned environment. |
| Domain randomization | Explicit nominal, randomized training, low-friction OOD, and COM-shift OOD profiles, recorded in per-episode metadata. | Distribution ranges and resulting sampled values must be audited from actual output. |
| Batch collection | CLI, deterministic high-level command schedule, stable per-episode IDs and seeds, HDF5 resume, append-only JSONL manifest. | Large-scale throughput/storage and long-run stability remain unmeasured. |
| Crash recovery | HDF5 episode staging group is moved to its stable ID only after arrays and metadata flush. Interrupted pending groups are ignored by readers and reported by validation. Missing manifest rows are reconstructed from committed HDF5 metadata on resume. | Filesystem/process-interruption experiment remains to be run. |
| Episode split | OOD split membership can be inferred from `ood_*` collection-profile metadata; episode-level leakage validation remains. | Validate resulting counts and domains before training. |
| Matched model evaluation | Common evaluation harness runs MLP, Gaussian ensemble, and numeric JEPA on identical held-out episodes and logged command sequences; reports one-step errors, feature-group errors, autoregressive open-loop state/reward errors, and checkpoint hashes. | Needs fresh training checkpoints and a real research shard. |
| Risk estimator | Added inference function for saved pre-decision logistic risk model. Risk features remain current observation and candidate/model diagnostics only. | Must validate probability calibration on held-out decisions and runtime feature distribution. |
| Risk-aware MPC | Risk-gated closed-loop CEM reruns the optimizer with a non-negative uncertainty penalty when validation-thresholded risk probability is high; records probabilities and intervention rate. | Unit tests/fake-adapter checks are not a simulator experiment. |
| Closed-loop runner | CLI to run standard or risk-aware CEM through the pinned simulator adapter, with hashed model/controller provenance and immutable output files. | Run on Kaggle, compare paired seeds, and inspect simulator stability. |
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

1. **Visual modality:** The current stock Go2 task does not configure RGB/depth capture. The new adapter records actual proprioception and contact streams only. It does not invent frames. A camera-backed extension still requires a separately verified camera setup and capture API.
2. **JEPA:** Current implementation is a numeric/proprioceptive action-conditioned JEPA-style model, not a visual JEPA.
3. **Finite-set regret:** Oracle regret is relative to the sampled candidate set, not a global optimum.
4. **Ensemble vs. deterministic:** The pilot metrics previously recorded show the deterministic MLP currently has lower state RMSE than the Gaussian ensemble. Do not claim the ensemble is superior without new matched results.
5. **Risk calibration:** The pre-decision classifier is a compact logistic baseline. Its probability threshold and regret tolerance are validation-selected; probabilities are not guaranteed calibrated under a shifted runtime candidate distribution.
6. **OOD scope:** The collection profiles cover low friction and a fixed COM offset. They do not yet cover the complete actuator, terrain, push, observation-delay, missing-modality, and sensor-noise matrix.
7. **Hardware:** Physical Go2 collection, real-world counterfactual regret, sim-to-real validation, and hardware deployment are unavailable until a robot and safety protocol exist.

## Immediate Kaggle validation sequence

1. Switch to this branch without discarding Kaggle-local changes; verify exact Unitree commit and PPO checkpoint hash.
2. Install the repository editable with `--no-deps`; do not reinstall the simulator stack.
3. Run the collection CLI for 2–10 smoke episodes and verify HDF5 schema, action dimensions, ground-truth arrays, timestamps, domain metadata, and manifest.
4. Run the collection CLI again with identical IDs to confirm resume skips committed episodes. Simulate a missing manifest row and confirm it is repaired.
5. Measure transitions/second, storage/episode, and failure rate before scaling toward hundreds of episodes.
6. Collect randomized ID and explicit OOD profiles into the new research shard; infer and freeze the OOD episode split.
7. Train all three models using new checkpoint names and run matched evaluation.
8. Generate candidate sets and oracle labels per model/split; verify complete coverage and every replay diagnostic.
9. Train/evaluate the risk estimator, then compare standard and risk-aware CEM with paired seeds on ID and OOD.
10. Only after the above is stable, expand to sensor/actuator randomization and modality ablations.

## What this repository revision does not claim

No 500–1,000 episode research dataset was generated by this code-editing task. No new GPU training, full oracle sweep, full CEM experiment, camera capture, real Go2 run, or sim-to-real result is claimed. Those require executing the new pipeline in the pinned Kaggle environment and recording its outputs.
