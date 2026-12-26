# Kaggle hand-off after the completed Phase 4 work

**Use this document for the current 10-episode Go2 pilot.** The notebook's labels Phase 4A/4B/4C do not line up exactly with the repository's numbered Phases 4/5/6. Follow the artifact state below, not the phase number alone.

## Already completed — do not rerun

The current Kaggle pilot has:

- 8 ID episodes (seeds 4000–4007) and 2 low-friction OOD episodes (seeds 9000–9001).
- 1,000 transitions per episode; 10,000 transitions total.
- Frozen episode split: seeds 4000–4005 train, 4006 validation, 4007 test-ID, and 9000–9001 test-OOD.
- Phase 4A dataset QA/consolidation/split; Phase 4B deterministic residual MLP; Phase 4C dimension-wise error diagnostics.
- A probabilistic Gaussian ensemble and interval-calibration run.

Do **not** retrain PPO, recollect Phase 3, redo Phase 4A/4B/4C, or overwrite the existing checkpoints and reports.

## Why a small additional model-training step is required

The simulator-oracle adapter reconstructs a 44-D state by taking actor observation fields [0:6] and [9:end]; the embedded command at [6:9] is the 3-D planner action. Reward must be a separate scalar model target.

The planning contract is therefore:

| Item | Shape |
|---|---:|
| State input | 44 |
| Twist action input | 3 |
| Model input | 47 |
| Predicted state delta | 44 |
| Predicted reward | 1 |
| Model target | 45 |

The earlier notebook baseline was trained on the complete 47-D actor observation, and its deterministic target was a 47-D next-observation delta. That is useful for the Phase 4 state-prediction experiment, but it is **not** a compatible reward-predicting MPC checkpoint. Without a guard, the old planner would interpret the final state-delta output as reward. The planning code now rejects that mismatch instead of silently continuing.

First inspect the checkpoint shapes. If the ensemble you already trained reports obs_dim=44, input_dim=47, and target_dim=45, it is already compatible and you can skip the extra model training. If it reports obs_dim=47 and target_dim=47, follow the bridge/training steps below. The bridge reuses your existing raw rollout NPZs; it does not recollect data.

## Cell 1 — inspect the existing checkpoints

Run this once in the Kaggle notebook. It only reads checkpoint metadata.

~~~python
from pathlib import Path
import torch

root = Path("/kaggle/working/go2-wm/outputs")
for path in sorted(root.rglob("*.pt")):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"SKIP {path}: {exc}")
        continue
    if not isinstance(payload, dict):
        continue
    print(
        path,
        "obs_dim=", payload.get("obs_dim"),
        "action_dim=", payload.get("action_dim"),
        "input_dim=", payload.get("input_dim"),
        "target_dim=", payload.get("target_dim"),
        "target_schema=", payload.get("target_schema"),
    )
~~~

Keep the current Phase 4 checkpoints unchanged. If one already satisfies the 44/3/45 contract, use it for Phase 8 after updating/re-pulling this repository; otherwise continue.

## Cell 2 — locate the original rollout files

~~~python
from pathlib import Path

rollouts = sorted(Path("/kaggle/working/go2-wm/outputs").rglob("go2_rollout.npz"))
for path in rollouts:
    print(path)
~~~

There must be exactly one canonical rollout for each seed 4000–4007 and 9000–9001. If this prints duplicate copies, pass only the specific Phase 3 ID and OOD directories to the preparation command. The new script intentionally stops on duplicate or missing seed IDs.

## Cell 3 — build a separate planning-compatible HDF5 shard

Pull the repository branch containing the fixes, or use the corresponding updated files, then run from the repository root:

~~~bash
cd /kaggle/working/go2-wm
git fetch origin
git checkout codex/phase4-postphase8-alignment
git pull --ff-only
python -m pip install -e . --no-deps
~~~

Run the preparation script. Set each --rollout-root to a canonical Phase 3 folder containing the original episode subfolders. The broad outputs directory is acceptable only when it contains no duplicate copies of these seeds.

~~~bash
PYTHONPATH=src python scripts/phase4_prepare_planning_data.py \
  --rollout-root /kaggle/working/go2-wm/outputs \
  --shard outputs/phase4_planning/go2_planning_episodes.h5 \
  --split outputs/phase4_planning/splits.json
~~~

Expected summary: 10 episodes, 10,000 transitions, with split sizes 6 / 1 / 1 / 2. This writes **new** outputs under outputs/phase4_planning/; it refuses to overwrite files. The model input/target schema will be 44-D state + 3-D twist, predicting 44-D state delta + scalar reward.

## Cell 4 — train only the planning-compatible models, if needed

Skip a model if its checkpoint already passes the 44/3/45 shape check. In the known 47-D state-only case, train these new planning versions in a separate directory:

~~~bash
cd /kaggle/working/go2-wm
go2wm-train-dynamics \
  --shard outputs/phase4_planning/go2_planning_episodes.h5 \
  --split outputs/phase4_planning/splits.json \
  --output outputs/phase4_planning/deterministic_mlp/deterministic_mlp.pt \
  --epochs 100 --batch-size 512 --seed 2026

go2wm-train-ensemble \
  --shard outputs/phase4_planning/go2_planning_episodes.h5 \
  --split outputs/phase4_planning/splits.json \
  --output outputs/phase4_planning/probabilistic_ensemble/ensemble.pt \
  --members 5 --epochs 50 --batch-size 512 --seed 2026
~~~

Evaluate the planning versions on both held-out groups:

~~~bash
go2wm-evaluate-dynamics --shard outputs/phase4_planning/go2_planning_episodes.h5 \
  --checkpoint outputs/phase4_planning/deterministic_mlp/deterministic_mlp.pt \
  --split-name test_id --output outputs/phase4_planning/deterministic_mlp/test_id.json

go2wm-evaluate-dynamics --shard outputs/phase4_planning/go2_planning_episodes.h5 \
  --checkpoint outputs/phase4_planning/deterministic_mlp/deterministic_mlp.pt \
  --split-name test_ood --output outputs/phase4_planning/deterministic_mlp/test_ood.json

go2wm-evaluate-ensemble --shard outputs/phase4_planning/go2_planning_episodes.h5 \
  --checkpoint outputs/phase4_planning/probabilistic_ensemble/ensemble.pt \
  --split test_id --output outputs/phase4_planning/probabilistic_ensemble/test_id.json

go2wm-evaluate-ensemble --shard outputs/phase4_planning/go2_planning_episodes.h5 \
  --checkpoint outputs/phase4_planning/probabilistic_ensemble/ensemble.pt \
  --split test_ood --output outputs/phase4_planning/probabilistic_ensemble/test_ood.json
~~~

Do not replace or delete your original Phase 4 metrics. These are additional matched planning-schema baselines, not a rerun of Phase 4.

## Phase 8 — generate candidate decisions and validate simulator replay

Start with a **compute-limited pilot**: 16 candidates per state, horizon 10, one decision every 100 transitions. Use the same parameters for every split. This is a pipeline pilot; the small held-out episode counts are not sufficient for strong statistical claims.

~~~bash
for group in train validation test_id test_ood; do
  go2wm-plan-decisions \
    --shard outputs/phase4_planning/go2_planning_episodes.h5 \
    --split outputs/phase4_planning/splits.json \
    --model ensemble \
    --checkpoint outputs/phase4_planning/probabilistic_ensemble/ensemble.pt \
    --output outputs/phase8/decisions_${group}.jsonl \
    --split-name "$group" --candidates 16 --horizon 10 --stride 100 --seed 2026
done
~~~

First run exactly one test-ID oracle decision. The script must be run from the **same pinned Unitree mjlab checkout** used to collect the source rollouts:

~~~bash
export GO2_WM_DIR=/kaggle/working/go2-wm
export GO2_POLICY_CHECKPOINT=/kaggle/working/go2_phase1_artifacts/go2_policy.pt
cd /kaggle/working/unitree_rl_mjlab
python "$GO2_WM_DIR/scripts/phase8_run_oracle_jsonl.py" \
  --decisions "$GO2_WM_DIR/outputs/phase8/decisions_test_id.jsonl" \
  --output "$GO2_WM_DIR/outputs/phase8/oracle_test_id.jsonl" \
  --start 0 --stop 1
~~~

Proceed only if the replay error is at or below the configured threshold and the state-reconstruction gate passes. If it fails, stop; do not raise the tolerance just to obtain labels.

A timestep-zero replay does **not** test prefix reconstruction. Run a second smoke test using a decision whose recorded timestep is nonzero. With this hand-off's `--stride 100` generation, decision row index 1 is expected to be timestep 100 in the first episode; verify that in the JSONL before running:

~~~bash
python - <<'PY'
import json
p="/kaggle/working/go2-wm/outputs/phase8/decisions_test_id.jsonl"
rows=[json.loads(x) for x in open(p) if x.strip()]
print([(i, r["decision_id"], r["timestep"], len(r["oracle_context"]["replay_prefix_commands"]))
       for i, r in enumerate(rows[:3])])
assert len(rows) > 1 and rows[1]["timestep"] > 0
PY
python "$GO2_WM_DIR/scripts/phase8_run_oracle_jsonl.py" \
  --decisions "$GO2_WM_DIR/outputs/phase8/decisions_test_id.jsonl" \
  --output "$GO2_WM_DIR/outputs/phase8/oracle_test_id_nonzero_smoke.jsonl" \
  --start 1 --stop 2
~~~

Both the original source replay and every candidate replay must pass. Record the nonzero prefix length and all replay errors. Do not start the full oracle batch unless both smoke tests pass.

After the smoke test passes, finish the oracle records for each group. The runner resumes from existing decision IDs, so it is safe to call again with the full range:

~~~bash
for group in train validation test_id test_ood; do
  python "$GO2_WM_DIR/scripts/phase8_run_oracle_jsonl.py" \
    --decisions "$GO2_WM_DIR/outputs/phase8/decisions_${group}.jsonl" \
    --output "$GO2_WM_DIR/outputs/phase8/oracle_${group}.jsonl"
done
~~~

Attach labels. The updated command now refuses to silently drop unlabeled decisions:

~~~bash
cd "$GO2_WM_DIR"
for group in train validation test_id test_ood; do
  go2wm-attach-oracle \
    --decisions "outputs/phase8/decisions_${group}.jsonl" \
    --oracle "outputs/phase8/oracle_${group}.jsonl" \
    --output "outputs/phase8/decisions_${group}_labeled.jsonl"
done
cat outputs/phase8/decisions_{train,validation,test_id,test_ood}_labeled.jsonl \
  > outputs/phase8/decisions_all_labeled.jsonl
~~~

The labels are finite-candidate regret against the best simulator-tested candidate, not global optimality. Do not use oracle costs, residuals or regret as risk-model input features.

## Phases 9–10 — risk recognition and offline intervention

By default, epsilon is the 90th percentile of validation-episode finite-set regret. This threshold is selected without looking at test-ID or test-OOD labels. A fixed --epsilon is allowed only if it was pre-registered independently of test results.

~~~bash
go2wm-train-risk train \
  --decisions outputs/phase8/decisions_all_labeled.jsonl \
  --split outputs/phase4_planning/splits.json \
  --output outputs/phase9/decision_risk.json \
  --epsilon YOUR_VALIDATION_CHOSEN_EPSILON

go2wm-train-risk evaluate \
  --decisions outputs/phase8/decisions_all_labeled.jsonl \
  --split outputs/phase4_planning/splits.json \
  --checkpoint outputs/phase9/decision_risk.json \
  --split-name test_id --output outputs/phase9/risk_test_id.json

go2wm-train-risk evaluate \
  --decisions outputs/phase8/decisions_all_labeled.jsonl \
  --split outputs/phase4_planning/splits.json \
  --checkpoint outputs/phase9/decision_risk.json \
  --split-name test_ood --output outputs/phase9/risk_test_ood.json

python scripts/phase10_intervention.py \
  --decisions outputs/phase8/decisions_all_labeled.jsonl \
  --risk-checkpoint outputs/phase9/decision_risk.json \
  --split outputs/phase4_planning/splits.json \
  --output outputs/phase10/intervention.json
~~~

The current pilot contains only one validation and one ID-test episode. Treat risk metrics and OOD conclusions as exploratory; add more independent episodes before making a publication-level claim. Phase 10 is an offline per-decision candidate-set comparison, not sequential closed-loop control.

## What is not required next

- Phase 7 numeric JEPA is optional until the reward-aware MPC/oracle path works with the deterministic and ensemble baselines.
- Phase 11 requires suitable physical Go2 data or robot access and is not part of the immediate Kaggle run.
- No further PPO training, Phase 3 collection or Phase 4 EDA/diagnostic rerun is required for this hand-off.
