# Go2 World Model Reliability

## Fresh Kaggle research pipeline

The staged notebook is [03_go2_full_research_pipeline_kaggle.ipynb](notebooks/03_go2_full_research_pipeline_kaggle.ipynb).
It checks the pinned repository/simulator/controller inputs, uses a unique
artifact directory, and keeps full collection, GPU training, replay labels,
and paired closed-loop MPC behind explicit opt-ins. The exact setup, input
paths, pinned commit requirements, smoke checks, and resource estimates are in
the notebook. Its replay labels are finite-candidate simulator references, not
claims of global optimality or exact simulator ground truth.

**Working title:** *When Should a World Model Be Trusted? Decision-Aware Error Recognition for Model-Based RL Planning*

**Research question:** Before executing a planned action, can we recognize when an action-conditioned world model is likely to mis-rank candidate action sequences enough to cause meaningful decision regret?

The main platform is the **Unitree Go2 quadruped** in the official [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) simulation stack. The central contribution is decision-aware reliability assessment, not merely training a new world-model architecture.

## Research design and phases

For the proposal-wide 16-phase roadmap and current evidence-based implementation audit, see [MASTER_IMPLEMENTATION_PLAN.md](docs/MASTER_IMPLEMENTATION_PLAN.md) and [IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md). The current multimodal storage contract is [schema 1.1](docs/MULTIMODAL_SCHEMA_V1_1.md), and the sequential planner API is documented in [CEM-MPC](docs/CEM_MPC.md). These documents distinguish source-code readiness from unit tests, simulator integration and scientific validation.

The repository now includes runnable code and a command-by-command [Phases 2–11 runbook](docs/PHASE2_TO_11_RUNBOOK.md). For the current Kaggle pilot, whose Phase 4A/4B/4C data and model work is already complete, use the dedicated [post-Phase-4 Kaggle hand-off](docs/POST_PHASE4_KAGGLE_HANDOFF.md) rather than restarting earlier phases. Code readiness is separate from experimental completion: simulation data collection, world-model training, counterfactual oracle evaluation and all reported results still need to be run and inspected.
Read [the Phase 11 real-data validation protocol](docs/PHASE11_REAL_DATA_VALIDATION.md) for QuadSLAM acquisition, extraction, the shared 30-D feature schema and evaluation limits. Read [the research design](docs/RESEARCH_DESIGN.md) for hypotheses, regret definition, anti-leakage rules and metrics. Read [the revised phase plan](docs/PHASES_1_TO_5.md) for implementation steps and exit criteria.

| Phase | Purpose |
|---|---|
| 1 | Go2 simulator and locomotion-controller bring-up |
| 2 | Simulator characterization and evidence-based validation |
| 3 | Freeze data protocol and collect pilot |
| 4 | Dataset expansion, quality control, EDA and episode-level splits |
| 5 | Deterministic action-conditioned MLP baseline |
| 6 | Probabilistic action-conditioned ensemble |
| 7 | Action-conditioned JEPA-style latent model |
| 8 | MPC candidate-set evaluation and counterfactual regret labels |
| 9 | Pre-decision risk recognition and calibration |
| 10 | Risk-triggered planner intervention and ablations |
| 11 | Real Go2 dataset validation and conditional sim-to-real transfer |

**Status caution:** software pipeline and synthetic software tests do not establish Go2 simulation validity or scientific results. The running Kaggle Phase 1 job must finish and its artifacts must be inspected. Phases 2–10 remain experiment/data dependent; Phase 11 is conditional on physical Go2 data or hardware and must be marked not conducted without it.

## Architecture strategy
Compare sequentially under matched inputs, episode splits and action horizons:
1. Deterministic action-conditioned MLP — point-prediction baseline.
2. Probabilistic action-conditioned ensemble — uncertainty-aware state/reward baseline.
3. Action-conditioned JEPA-style model — latent future-prediction alternative.
4. Optional JEPA ensemble — only after the single-model comparison is stable.

Action conditioning is required for every planning model. Ensemble disagreement is not decision risk. Dreamer/RSSM, transformers, diffusion and object-centric models are deferred unless a demonstrated limitation justifies them.

## Phase 1 on Kaggle

Open [`notebooks/01_go2_phase1_kaggle.ipynb`](notebooks/01_go2_phase1_kaggle.ipynb) in Kaggle and follow [`docs/KAGGLE_PHASE1.md`](docs/KAGGLE_PHASE1.md). The notebook clones and records the official simulator revision, installs pinned dependencies, trains a Go2 velocity policy, and records a short checkpoint-backed rollout. Phase 1 is not complete until the Kaggle run and rollout have been inspected.

## Quick start

For the complete command sequence from Phase 2 through Phase 11, follow [PHASE2_TO_11_RUNBOOK.md](docs/PHASE2_TO_11_RUNBOOK.md). It reuses the existing PPO checkpoint and does not retrain the controller.
1. Read [RESEARCH_DESIGN.md](docs/RESEARCH_DESIGN.md), [the phase plan](docs/PHASES_1_TO_5.md) and [the integration guide](docs/GO2_MJLAB_INTEGRATION.md).
2. Set up the official simulator using its current upstream instructions. Pin the exact upstream commit and package versions.
3. Copy configs/dataset.example.yaml to a private run configuration and fill in actual task/checkpoint details.
4. Run the adapter smoke test before collecting a pilot.
5. Collect HDF5 shards; validate them; split by complete episode; run EDA.
6. Train deterministic baseline, then ensemble; do not skip baselines to jump directly to JEPA.

Install:
~~~bash
pip install -e ".[dev,model]"
~~~

The scripts intentionally do not invent a Unitree mjlab Python API. The simulator adapter is an explicit integration boundary because upstream APIs can change.

## Phase 1 rollout format

The checkpoint-backed recorder preserves the pilot keys and now additionally saves raw simulator ground truth, foot contact sensor values, foot poses, high-level twist commands, raw/clipped policy actions, processed joint targets, actuator controls, episode/timestep IDs and provenance. See [the rollout schema](docs/ROLLOUT_SCHEMA.md). The CLI currently records one episode per invocation; it is not yet the dataset-scale multi-episode collector.

## RGB-D JEPA and real Go2 camera evaluation

The depth-only checkpoint remains supported by `visual_jepa`. The RGB-D path is a separate `rgbd_jepa` checkpoint that adds an RGB encoder and RGB/depth fusion while retaining the EMA target encoder, action-conditioned latent predictor, state/reward probes, and latent-only open-loop rollout. RGB and depth are aligned independently to the latest timestamp at or before each observation, then rejected if their selected timestamps exceed the configured synchronization tolerance. Depth is metric meters with an explicit validity mask; the model does not need pixel reconstruction.

The current physical RGB-D source is [`nullPointerExcept1on/realworld_go2_task0`](https://huggingface.co/datasets/nullPointerExcept1on/realworld_go2_task0), a 50-episode, 10 FPS LeRobot dataset with RGB and depth cameras and an Apache-2.0 license. Its `action` field is recorded measured body velocity, not a command. Its 7-D task state is not the Go2 44-D planner observation or the Phase 11 30-D proprioceptive schema. The adapter preserves the measured velocity under its own name and does not synthesize either missing interface. Real-data evaluation reports only frozen RGB-D encoder feature-distribution comparisons against simulator test-ID/test-OOD frames; it does not report action-conditioned dynamics or real-world planning regret.

### Kaggle commands

Use a new run directory and a camera-enabled simulation shard/split. Existing outputs are never overwritten:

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

For the full matched report, add `--rgbd-jepa "$OUT/rgbd_jepa.pt"` to the existing `go2wm-matched-evaluation` command and provide the existing MLP, ensemble, and numeric JEPA checkpoints. For MPC candidate generation, use `go2wm-plan-decisions --shard "$SIM_SHARD" --checkpoint "$OUT/rgbd_jepa.pt" --model rgbd_jepa --split "$SPLIT" --split-name test_id --output "$OUT/decisions_test_id.jsonl" --candidate-generator cem`.

For live CEM, run inside the pinned Mjlab checkout with a new output path:

~~~bash
go2wm-run-mpc --model rgbd_jepa --world-model "$OUT/rgbd_jepa.pt" \
  --controller-checkpoint "$CHECKPOINT" --simulator-root "$UNITREE_MJLAB_DIR" \
  --episodes 2 --max-steps 100 --output "$OUT/rgbd_cem_smoke.json"
~~~

Decode the public real dataset one episode at a time with a pinned LeRobot v3 compatible install. The exporter records the resolved dataset revision and source feature metadata. It writes decoded NPZ files and a provenance JSON; importing stores metric depth, camera times, source episode IDs, licenses, camera/depth metadata and input SHA-256 hashes:

~~~bash
go2wm-export-real-rgbd --repo-id nullPointerExcept1on/realworld_go2_task0 \
  --output-dir "$OUT/decoded_real_rgbd"
ARGS=()
for f in "$OUT"/decoded_real_rgbd/episode_*.npz; do ARGS+=(--input "$f"); done
go2wm-import-real-rgbd "${ARGS[@]}" \
  --metadata "$OUT/decoded_real_rgbd/dataset_metadata.json" \
  --output "$OUT/real_go2_rgbd.h5"
go2wm-evaluate-real-rgbd --sim-shard "$SIM_SHARD" --split "$SPLIT" \
  --real-shard "$OUT/real_go2_rgbd.h5" --checkpoint "$OUT/rgbd_jepa.pt" \
  --output "$OUT/real_representation_distribution.json" \
  --max-frames-per-episode 256
~~~

The first LeRobot decode/export pass, camera-enabled Mjlab collection, RGB-D JEPA training, and physical data evaluation still require execution in a compatible Kaggle runtime. See [the RGB-D Kaggle notebook](notebooks/02_rgbd_jepa_real_evaluation.ipynb) and [implementation status](docs/IMPLEMENTATION_STATUS.md).

## Dataset contract
Each transition is action-conditioned and episode-aware:

~~~text
(obs_t, action_t, reward_t, obs_next, terminated, truncated)
~~~

Initially use numeric proprioception and high-level command sequences with a fixed verified low-level policy. Store high-level commands and low-level actuator actions separately. Store model-input observations separately from simulator ground-truth state. Optional RGB/depth frames require explicit camera configuration and timestamp alignment; proprioception-only data must not be described as visual/multimodal data.

Splits are by **whole episode**, never by randomly splitting adjacent timesteps. Define OOD conditions before collecting/evaluating held-out OOD episodes.

## Methodological safeguards
- Regret is relative to an explicitly defined finite candidate action set, not global optimality.
- Risk-estimator inputs must be available before action execution. Future residuals, realized outcomes and regret labels are targets only.
- Tune model selection, risk thresholds and calibration on validation data, not test/OOD data.
- Simulation robustness, real-trajectory prediction transfer and physical closed-loop deployment are distinct claims.
- Passing software tests does not establish simulator validity or research success.

## Repository layout
- src/go2_wm/: reusable data, validation, split and baseline utilities
- scripts/: CLI entry points
- configs/: example configuration
- docs/: research design, phase plan, integration guide and schema
- tests/: synthetic unit tests (not Go2 performance tests)

## Reproducibility
Record simulator commit, package versions, task ID, controller checkpoint hash, control/simulation frequency, seeds, domain-randomization ranges, camera settings, candidate-set definition, MPC horizon, dataset manifest and model configs. Never mix pilot/calibration episodes into final test splits.

