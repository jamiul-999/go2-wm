#!/usr/bin/env bash
# Train/evaluate matched Go2 world-models on a frozen episode-level split.
set -euo pipefail
WM="${WM:-/kaggle/working/go2-wm}"; SHARD="${SHARD:-$WM/outputs/research/go2_research_v1.h5}"
SPLIT="${SPLIT:-$WM/outputs/research/go2_research_split_v1.json}"; DEVICE="${DEVICE:-cuda}"
MLP="$WM/checkpoints/research_dynamics_v1.pt"; ENS="$WM/checkpoints/research_ensemble_v1.pt"
JEPA="$WM/checkpoints/research_jepa_v1.pt"; VJEPA="$WM/checkpoints/research_visual_jepa_v1.pt"; OUT="$WM/outputs/research"
for cmd in go2wm-validate go2wm-audit-research go2wm-profile-dataset go2wm-eda go2wm-split \
 go2wm-train-dynamics go2wm-train-ensemble go2wm-train-jepa go2wm-train-visual-jepa go2wm-matched-evaluation; do
 command -v "$cmd" >/dev/null || { echo "Missing $cmd; reinstall repo editable with --no-deps." >&2; exit 1; }
done
[[ -f "$SHARD" ]] || { echo "Missing shard $SHARD" >&2; exit 1; }
for x in "$SPLIT" "$MLP" "$ENS" "$JEPA" "$VJEPA" "$OUT/research_shard_audit_v1.json" "$OUT/storage_profile_v1.json" \
 "$OUT/research_eda_v1.json" "$OUT/matched_test_id_v1.json" "$OUT/matched_test_ood_v1.json"; do
 [[ ! -e "$x" ]] || { echo "Refusing to overwrite $x" >&2; exit 1; }
done
mkdir -p "$OUT" "$WM/checkpoints"
go2wm-validate --shard "$SHARD"
go2wm-audit-research --shard "$SHARD" --depth-size 64 --min-per-profile 1 --output "$OUT/research_shard_audit_v1.json"
go2wm-profile-dataset --shard "$SHARD" --target-episodes 500 --target-steps-per-episode 1000 --output "$OUT/storage_profile_v1.json"
go2wm-eda --shard "$SHARD" --output "$OUT/research_eda_v1.json"
go2wm-split --shard "$SHARD" --output "$SPLIT" --seed 2026 --infer-ood-from-metadata
python - "$SPLIT" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
for k,v in s["splits"].items(): print(f"{k}: {len(v)} episodes")
PY
go2wm-train-dynamics --shard "$SHARD" --split "$SPLIT" --output "$MLP" --epochs 100 --batch-size 1024 --seed 2026
go2wm-train-ensemble --shard "$SHARD" --split "$SPLIT" --output "$ENS" --members 5 --epochs 50 --batch-size 1024 --seed 2026 --device "$DEVICE"
go2wm-train-jepa --shard "$SHARD" --split "$SPLIT" --output "$JEPA" --epochs 100 --batch-size 1024 --latent 128 --seed 2026
go2wm-train-visual-jepa --shard "$SHARD" --split "$SPLIT" --output "$VJEPA" --epochs "${VISUAL_EPOCHS:-60}" --batch-size 128 --latent 128 --seed 2026
go2wm-matched-evaluation --shard "$SHARD" --split "$SPLIT" --split-name test_id --mlp "$MLP" --ensemble "$ENS" --jepa "$JEPA" --visual-jepa "$VJEPA" --device "$DEVICE" --output "$OUT/matched_test_id_v1.json"
go2wm-matched-evaluation --shard "$SHARD" --split "$SPLIT" --split-name test_ood --mlp "$MLP" --ensemble "$ENS" --jepa "$JEPA" --visual-jepa "$VJEPA" --device "$DEVICE" --output "$OUT/matched_test_ood_v1.json"
sha256sum "$MLP" "$ENS" "$JEPA" "$VJEPA" "$OUT/matched_test_id_v1.json" "$OUT/matched_test_ood_v1.json" > "$OUT/research_artifact_hashes_v1.txt"
echo "Training and matched evaluation complete: $OUT"
