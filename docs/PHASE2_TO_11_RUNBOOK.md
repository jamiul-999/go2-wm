# Go2 World-Model Reliability: Phases 2–11 Runbook

This is the generic clean-run procedure. For the active pilot that has already completed rollout collection and notebook Phase 4A/4B/4C plus ensemble calibration, start with [POST_PHASE4_KAGGLE_HANDOFF.md](POST_PHASE4_KAGGLE_HANDOFF.md); do not replay the earlier steps below unless a specific artifact is missing.

This runbook starts after the existing Phase 1 PPO checkpoint is saved. It **does not retrain PPO**. Keep the active Phase 1 Kaggle session running until it finishes; do not interrupt it to update the repository.

## What “complete” means here

The repository has experiment code, schemas, scripts, configurations and evaluation entry points for Phases 2–11. This is not the same as claiming all experiments have run. Phases 3–10 need the Phase 1 artifacts, enough episodes, model training and simulator-oracle jobs. The Phase 8 adapter must pass its replay gate on the actual Kaggle mjlab runtime before any oracle labels are trusted. Phase 11 remains conditional on synchronized physical Go2 data or robot access.

## Frozen data/action contract

- **Model state:** 44-D actor proprioception, built from actor observation indices `[0:6]` and `[9:end]`. The embedded command fields `[6:9]` are removed.
- **Planner action:** 3-D body-frame twist `[vx, vy, yaw_rate]`, in m/s, m/s and rad/s.
- **Low-level controller:** the existing PPO checkpoint maps twist commands to 12 joint-position actions. These actions are audit fields, not the world-model action.
- **Target:** next 44-D state minus current 44-D state, plus scalar simulator reward.
- **Leakage boundary:** simulator ground truth, critic observations, raw contact/force sensors, residuals, oracle costs and regret are audit/target fields only. The Phase 9 risk model uses only pre-decision candidate/model diagnostics.
- **Split unit:** entire episodes. Do not randomly split timesteps from the same episode.
- **OOD:** define the parameter ranges and episode IDs before collecting OOD episodes. Do not retrospectively call difficult test episodes OOD.

## 0. Paths and environment

After Phase 1 finishes, verify that the saved checkpoint exists in the same Kaggle session. Example Kaggle paths:

```bash
export GO2_WM_DIR=/kaggle/working/go2-wm
export UNITREE_MJLAB_DIR=/kaggle/working/unitree_rl_mjlab
export CHECKPOINT=/kaggle/working/go2_phase1_artifacts/go2_policy.pt
export PYTHONPATH="$GO2_WM_DIR/src:$PYTHONPATH"
test -f "$CHECKPOINT" && sha256sum "$CHECKPOINT"
cd "$GO2_WM_DIR"
git pull --ff-only
python -m pip install -e ".[dev,model]"
```

The simulator checkout and Python environment must match the Phase 1 run. Do not update mjlab to a different revision between collection and replay. If Phase 1 and the later notebook run in different Kaggle sessions, download the Phase 1 artifact ZIP first and restore the checkpoint to the path above. Kaggle `/working` storage is session-local.

## Phase 2 — characterize simulator and controller

Run the config exporter from the pinned simulator checkout:

```bash
cd "$UNITREE_MJLAB_DIR"
python "$GO2_WM_DIR/scripts/phase2_export_upstream_config.py" \
  --task Unitree-GO2-Flat --play-config \
  --output "$GO2_WM_DIR/outputs/phase2_resolved_config.json"
```

Characterize the Phase 1 rollout NPZ once it exists:

```bash
python "$GO2_WM_DIR/scripts/phase2_characterize.py" \
  --npz /kaggle/working/go2_phase1_artifacts/rollout/go2_rollout.npz \
  --output "$GO2_WM_DIR/outputs/phase2_characterization.json"
```

Inspect the JSON, rollout manifest and resolved config together. Verify task, control interval, simulator commit, PPO checkpoint hash, array shape/finiteness, command/velocity tracking and termination flags. One 500-step rollout is only a smoke test; it is not command-space coverage or real-robot validation.

## Phase 3 — collect pilot episodes and freeze the protocol

First collect a small ID pilot to test the full recorder path. The default collector uses the existing PPO checkpoint, independent seeds, and does not train the policy:

```bash
cd "$GO2_WM_DIR"
N_EPISODES=3 STEPS=1000 BASE_SEED=3000 \
  UNITREE_MJLAB_DIR="$UNITREE_MJLAB_DIR" GO2_WM_DIR="$GO2_WM_DIR" \
  CHECKPOINT="$CHECKPOINT" OUT_ROOT="$GO2_WM_DIR/outputs/phase3_id_pilot" \
  bash scripts/phase3_collect_pilot.sh
```

Inspect every pilot manifest and episode before scaling. Then collect more ID data. The starter defaults are 20 episodes × 1,500 transitions; increase only after the pilot is stable and Kaggle storage/runtime permit it:

```bash
N_EPISODES=20 STEPS=1500 BASE_SEED=4000 \
  UNITREE_MJLAB_DIR="$UNITREE_MJLAB_DIR" GO2_WM_DIR="$GO2_WM_DIR" \
  CHECKPOINT="$CHECKPOINT" OUT_ROOT="$GO2_WM_DIR/outputs/phase3_id" \
  bash scripts/phase3_collect_pilot.sh
```

Collect a separately seeded OOD test set using **one predeclared domain**. The included low-friction and COM-shift JSON files are proposed simulator perturbations, not claims of physically calibrated Go2 distributions. Confirm the simulator accepts the values and record the choice in the experiment protocol before collecting. Example:

```bash
N_EPISODES=10 STEPS=1500 BASE_SEED=9000 \
  UNITREE_MJLAB_DIR="$UNITREE_MJLAB_DIR" GO2_WM_DIR="$GO2_WM_DIR" \
  CHECKPOINT="$CHECKPOINT" OUT_ROOT="$GO2_WM_DIR/outputs/phase3_ood_low_friction" \
  DOMAIN_CONFIG="$GO2_WM_DIR/configs/domains/ood_low_friction.json" \
  bash scripts/phase3_collect_pilot.sh
```

Do not train on these held-out OOD episodes. If the domain override causes invalid physics or unstable rollouts, reject that OOD definition and revise it before collecting the final test set.

## Phase 4 — convert, validate, EDA and split by episode

Gather every ID and OOD NPZ and give each episode a unique, stable ID. Example:

```bash
mapfile -t NPZS < <(find outputs/phase3_id outputs/phase3_ood_low_friction \
  -name go2_rollout.npz -type f | sort)
IDS=()
for f in "${NPZS[@]}"; do
  if [[ "$f" == *phase3_ood_low_friction* ]]; then IDS+=("ood_$(basename "$(dirname "$f")")")
  else IDS+=("id_$(basename "$(dirname "$f")")"); fi
done
go2wm-convert-rollouts --inputs "${NPZS[@]}" --output outputs/go2_episodes.h5 \
  --episode-ids "${IDS[@]}"
python scripts/phase4_eda.py --shard outputs/go2_episodes.h5 --output-dir outputs/phase4_eda
go2wm-validate --help
python scripts/phase4_make_splits.py --shard outputs/go2_episodes.h5 \
  --output outputs/splits.json --seed 2026 --ood-prefix ood_
```

Run the validator and inspect its report before splitting. The included splitter identifies predeclared OOD episode IDs by the `ood_` prefix and writes separate `train`, `validation`, `test_id` and `test_ood` lists. Use explicit IDs rather than relying on accidental path ordering: the conversion command above gives ID trajectories an `id_` prefix and OOD trajectories an `ood_` prefix. The split manifest must be saved and reused unchanged by all three models and downstream risk analysis. Do not proceed until validation reports no non-finite arrays, mismatched transition lengths, duplicate IDs or invalid terminal flags.

## Phase 5 — deterministic action-conditioned MLP baseline

```bash
go2wm-train-dynamics --shard outputs/go2_episodes.h5 --split outputs/splits.json \
  --output checkpoints/dynamics_mlp.pt --epochs 100 --batch-size 1024 --seed 2026
go2wm-evaluate-dynamics --shard outputs/go2_episodes.h5 \
  --checkpoint checkpoints/dynamics_mlp.pt --split-name test_id \
  --output outputs/dynamics_test_id.json
go2wm-evaluate-dynamics --shard outputs/go2_episodes.h5 \
  --checkpoint checkpoints/dynamics_mlp.pt --split-name test_ood \
  --output outputs/dynamics_test_ood.json
```

Select checkpoints using validation episodes only. Report one-step state-delta/reward errors and multi-step open-loop rollout errors. Do not tune on test_id or test_ood.

## Phase 6 — probabilistic Gaussian dynamics ensemble

Use the same shard and split:

```bash
go2wm-train-ensemble --help
go2wm-train-ensemble --shard outputs/go2_episodes.h5 --split outputs/splits.json \
  --output checkpoints/dynamics_ensemble.pt --members 5 --epochs 100 --seed 2026
go2wm-evaluate-ensemble --shard outputs/go2_episodes.h5 \
  --checkpoint checkpoints/dynamics_ensemble.pt --split-name test_id
go2wm-evaluate-ensemble-rollouts --shard outputs/go2_episodes.h5 \
  --checkpoint checkpoints/dynamics_ensemble.pt --split outputs/splits.json \
  --split-name test_id --output outputs/ensemble_rollouts_test_id.json
```

Retain aleatoric variance and between-member disagreement separately where available. Predictive interval coverage is a calibration diagnostic, not a decision-risk estimate.

## Phase 7 — numeric action-conditioned JEPA and matched comparison

```bash
go2wm-train-jepa --shard outputs/go2_episodes.h5 --split outputs/splits.json \
  --output checkpoints/jepa_numeric.pt --epochs 100 --batch-size 1024 --seed 2026
go2wm-evaluate-jepa --shard outputs/go2_episodes.h5 \
  --checkpoint checkpoints/jepa_numeric.pt --split-name test_id \
  --output outputs/jepa_test_id.json
python scripts/phase7_compare_models.py --shard outputs/go2_episodes.h5 \
  --split outputs/splits.json --mlp checkpoints/dynamics_mlp.pt \
  --ensemble checkpoints/dynamics_ensemble.pt --jepa checkpoints/jepa_numeric.pt \
  --output outputs/phase7_model_comparison.json
```

This implementation is a **numeric/proprioceptive JEPA-style predictor**, not image/video JEPA. The comparison should use exactly the same episode splits and report model size, training setup, validation-selected checkpoints, test_id/test_ood metrics and inference latency.

## Phase 8 — MPC candidate sequences and simulator-oracle finite-set regret

Generate decision logs for **all four** episode groups. The risk model needs train and validation oracle labels as well as held-out ID/OOD labels; generating only test_id decisions would leave it without training labels. Use the same candidate count, horizon, stride and seed in every invocation:

```bash
for group in train validation test_id test_ood; do
  go2wm-plan-decisions --shard outputs/go2_episodes.h5 --split outputs/splits.json \
    --model ensemble --checkpoint checkpoints/dynamics_ensemble.pt \
    --output "outputs/decisions_${group}.jsonl" --split-name "$group" \
    --candidates 64 --horizon 10 --stride 25 --seed 2026
done
```

Generate a separate JSONL for each split so the decision IDs and oracle outputs remain traceable. Once the oracle replay gate has passed for a one-decision smoke test, complete every decision in each split and attach its matching oracle file. Then concatenate the four labeled files in a fixed order:

```bash
for group in train validation test_id test_ood; do
  python scripts/phase8_run_oracle_jsonl.py \
    --decisions "outputs/decisions_${group}.jsonl" \
    --output "outputs/oracle_${group}.jsonl"
  go2wm-attach-oracle --decisions "outputs/decisions_${group}.jsonl" \
    --oracle "outputs/oracle_${group}.jsonl" \
    --output "outputs/decisions_${group}_labeled.jsonl"
done
cat outputs/decisions_{train,validation,test_id,test_ood}_labeled.jsonl \
  > outputs/decisions_all_labeled.jsonl
```

Before running the full oracle, execute only one decision with the pinned mjlab runtime and check replay. The adapter replays the recorded command prefix from a seeded simulator reset with the same low-level PPO controller and checks the reconstructed 44-D proprioceptive state against the saved state using the training observation scale. It refuses to label a decision if that check fails. Run from the exact simulator checkout:

```bash
export GO2_POLICY_CHECKPOINT="$CHECKPOINT"
cd "$UNITREE_MJLAB_DIR"
python "$GO2_WM_DIR/scripts/phase8_run_oracle_jsonl.py" \
  --decisions "$GO2_WM_DIR/outputs/decisions_test_id.jsonl" \
  --output "$GO2_WM_DIR/outputs/oracle_test_id.jsonl" --start 0 --stop 1
```

Only after the one-decision gate passes, run the remaining decision range in manageable batches by setting `--start` and `--stop`; the runner appends results and skips completed decision IDs. Do not relax the state replay tolerance just to obtain labels. If source-state replay fails, investigate the seed, simulator revision, checkpoint, startup randomization and command alignment; recapture data with the updated seeded Phase 1 recorder if necessary.

Attach the oracle costs to the matching decision log:

```bash
cd "$GO2_WM"
go2wm-attach-oracle --decisions outputs/decisions_ensemble.jsonl \
  --oracle outputs/oracle_ensemble.jsonl --output outputs/decisions_ensemble_labeled.jsonl
```

Finite-set regret for a decision is the oracle cost of the model-selected candidate minus the minimum oracle cost among the tested candidates. It does not establish global optimality. Oracle costs/residuals/regret are targets and audit fields only.

## Phase 9 — pre-decision high-regret recognition and calibration

```bash
go2wm-train-risk train --decisions outputs/decisions_all_labeled.jsonl \
  --split outputs/splits.json --output checkpoints/decision_risk.json --epsilon-quantile 0.90
go2wm-train-risk evaluate --decisions outputs/decisions_all_labeled.jsonl \
  --split outputs/splits.json --checkpoint checkpoints/decision_risk.json \
  --split-name test_id --output outputs/risk_test_id.json
```

By default, `epsilon` is selected as the 90th percentile of validation-episode finite-set regret; the selected value and method are saved in the risk checkpoint. A fixed `--epsilon` is permitted only when pre-registered independently of test labels. The probability threshold is selected on validation data. Report prevalence, AUROC/AUPRC, Brier score, reliability bins, false-positive and false-negative rates, precision, recall, F1 and specificity. The risk model must not read candidate oracle costs, simulator outcomes, future residuals, next states or regret as features.

## Phase 10 — offline intervention comparison

```bash
python scripts/phase10_intervention.py \
  --decisions outputs/decisions_ensemble_labeled.jsonl \
  --risk-checkpoint checkpoints/decision_risk.json --split outputs/splits.json \
  --output outputs/phase10_intervention.json
```

This compares baseline model-MPC selection against a validation-tuned uncertainty-triggered fallback and a decision-risk-triggered fallback on the finite candidate sets. Report mean cost, finite-set regret, high-regret rate, p95 regret and intervention rate on validation, test_id and test_ood. This is an **offline per-decision** evaluation; it is not sequential closed-loop MPC, robot deployment or a physical safety claim.

## Phase 11 — real Go2 dataset validation

The detailed dataset-specific protocol, schema, extraction, QC gates and claim boundaries are in [PHASE11_REAL_DATA_VALIDATION.md](PHASE11_REAL_DATA_VALIDATION.md). The primary candidate is the physical QuadSLAM Go2 dataset. It is not assumed to provide a verified high-level command stream, so its first evaluation is a matched 30-D state-only transfer diagnostic, not action-conditioned MPC validation.

First reconvert the simulator rollout NPZ files using the updated converter so the HDF5 shard retains raw base pose, world velocity and joint states. If those arrays are absent from the NPZ, rerun only the numeric rollout recorder with the existing PPO checkpoint; do not retrain PPO. Use the same episode IDs as the frozen split manifest and write a separate HDF5 shard. Then download one ROS1 bag and source a generated unitree_legged_msgs package matching the bag's message definitions/MD5s. The public dataset repository README documents the schema but does not include a built ROS package; obtain the matching definitions from the dataset authors or referenced legkilo source:

```bash
mapfile -t NPZS < <(find outputs/phase3_id outputs/phase3_ood_low_friction -name go2_rollout.npz -type f | sort)
IDS=()
for f in "${NPZS[@]}"; do
  if [[ "$f" == *phase3_ood_low_friction* ]]; then IDS+=("ood_$(basename "$(dirname "$f")")")
  else IDS+=("id_$(basename "$(dirname "$f")")"); fi
done
mkdir -p outputs/phase11/raw
go2wm-convert-rollouts --inputs "${NPZS[@]}" --output outputs/go2_episodes_phase11.h5 \
  --episode-ids "${IDS[@]}"

BAG_SHA256=$(sha256sum /data/QuadSLAM/Road00.bag | cut -d' ' -f1)
python scripts/phase11_extract_quadslam_ros1.py --bag /data/QuadSLAM/Road00.bag \
  --output outputs/phase11/raw/road00_50hz.npz --topic /low_state --target-hz 50 \
  --bag-sha256 "$BAG_SHA256"
python scripts/phase11_import_real.py --npz outputs/phase11/raw/road00_50hz.npz \
  --metadata outputs/phase11/raw/road00_50hz.json \
  --episode-id quadslam_road00 --output outputs/phase11/quadslam_real.h5
python -m go2_wm.phase11 prepare-sim --shard outputs/go2_episodes_phase11.h5 \
  --output outputs/phase11/sim_shared_30d.h5
python -m go2_wm.phase11 train-state --shard outputs/phase11/sim_shared_30d.h5 \
  --split outputs/splits.json --output checkpoints/phase11_state_only_30d.pt
python -m go2_wm.phase11 evaluate-sim --sim-shard outputs/phase11/sim_shared_30d.h5 \
  --split outputs/splits.json --split-name test_id \
  --checkpoint checkpoints/phase11_state_only_30d.pt --output outputs/phase11/sim_test_id.json
python -m go2_wm.phase11 evaluate-sim --sim-shard outputs/phase11/sim_shared_30d.h5 \
  --split outputs/splits.json --split-name test_ood \
  --checkpoint checkpoints/phase11_state_only_30d.pt --output outputs/phase11/sim_test_ood.json
python -m go2_wm.phase11 evaluate-real --real-shard outputs/phase11/quadslam_real.h5 \
  --checkpoint checkpoints/phase11_state_only_30d.pt \
  --output outputs/phase11/quadslam_transfer.json
```

The public real-data path has no command input. Do not feed measured velocity as if it were a command. A true action-conditioned physical evaluation remains conditional on a documented, synchronized 3-D command stream.

## Completion checklist and claim boundaries

- [ ] Phase 2 simulator config/provenance exported and inspected.
- [ ] Phase 3 independent ID/OOD episodes collected; protocol frozen.
- [ ] Phase 4 dataset QC, plots and episode-level split reviewed.
- [ ] Phase 5 deterministic MLP trained and test results saved.
- [ ] Phase 6 probabilistic ensemble trained and calibration/rollout metrics saved.
- [ ] Phase 7 numeric JEPA trained and matched comparison saved.
- [ ] Phase 8 simulator replay passes its source-state gate; oracle labels and coverage audited.
- [ ] Phase 9 risk classifier evaluated without leakage.
- [ ] Phase 10 offline intervention analysis completed.
- [ ] Phase 11 real-data adapter and QC gates run on a suitable physical Go2 sequence; report only observed-trajectory state-only transfer unless verified commands are available.

Never describe a phase as experimentally completed merely because its script exists or its unit tests pass. Keep raw artifacts, manifests, exact commits, split manifests, configs, checkpoints and metric JSON files together for reproducibility.
