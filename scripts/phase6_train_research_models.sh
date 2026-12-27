#!/usr/bin/env bash
# Restart-safe training/evaluation on one complete, immutable Go2 research split.
set -euo pipefail

WM="${WM:-/kaggle/working/go2-wm}"
SHARD="${SHARD:-$WM/outputs/research/go2_research_v1.h5}"
SPLIT="${SPLIT:-$WM/outputs/research/go2_research_split_v1.json}"
DEVICE="${DEVICE:-cuda}"
ID_EPISODES="${ID_EPISODES:-320}"
OOD_EACH="${OOD_EPISODES_PER_PROFILE:-20}"
STEPS="${STEPS:-1000}"
EXPECTED_TOTAL=$((ID_EPISODES + 9 * OOD_EACH))

MLP="$WM/checkpoints/research_dynamics_v1.pt"
ENS="$WM/checkpoints/research_ensemble_v1.pt"
JEPA="$WM/checkpoints/research_jepa_v1.pt"
VJEPA="$WM/checkpoints/research_visual_jepa_v1.pt"
OUT="$WM/outputs/research"

for cmd in go2wm-validate go2wm-audit-research go2wm-profile-dataset go2wm-eda go2wm-split \
  go2wm-train-dynamics go2wm-train-ensemble go2wm-train-jepa \
  go2wm-train-visual-jepa go2wm-matched-evaluation; do
  command -v "$cmd" >/dev/null || {
    echo "Missing $cmd; install this repo editable with --no-deps." >&2
    exit 1
  }
done
[[ -f "$SHARD" ]] || { echo "Missing research shard: $SHARD" >&2; exit 1; }
(( ID_EPISODES >= 3 && OOD_EACH >= 1 && STEPS >= 1 )) || {
  echo "Invalid expected collection sizes." >&2; exit 2;
}

mkdir -p "$OUT" "$WM/checkpoints"

# Structural validation is read-only and safe to repeat.
go2wm-validate --shard "$SHARD"

# Reconcile the shard contents with the declared full-scale collection schedule.
python - "$SHARD" "$ID_EPISODES" "$OOD_EACH" "$EXPECTED_TOTAL" <<'PY'
import collections, json, sys
import h5py
shard, id_count, ood_count, total = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
expected = {
    "train_randomized": id_count,
    "ood_low_friction": ood_count,
    "ood_com_shift": ood_count,
    "ood_mass_scale": ood_count,
    "ood_actuator_shift": ood_count,
    "ood_sensor_noise": ood_count,
    "ood_observation_delay": ood_count,
    "ood_joint_position_dropout": ood_count,
    "ood_rough_terrain": ood_count,
    "ood_push_disturbance": ood_count,
}
counts = collections.Counter()
transitions = 0
with h5py.File(shard, "r") as h5:
    for eid, group in h5["episodes"].items():
        if eid.startswith("_pending_") or str(group.attrs.get("commit_state", "complete")) != "complete":
            raise SystemExit(f"Incomplete episode group present: {eid}")
        meta = json.loads(group.attrs.get("metadata_json", "{}"))
        spec = meta.get("collection_spec", {})
        profile = spec.get("profile", meta.get("randomization_profile", "unknown"))
        counts[profile] += 1
        transitions += int(group.attrs.get("num_transitions", len(group["rewards"])))
actual = {key: int(counts.get(key, 0)) for key in expected}
unexpected = sorted(set(counts) - set(expected))
missing = {key: {"expected": value, "actual": actual[key]}
           for key, value in expected.items() if actual[key] != value}
print(json.dumps({"episodes": sum(counts.values()), "transitions": transitions,
                  "profile_counts": actual, "unexpected_profiles": unexpected,
                  "mismatches": missing}, indent=2))
if sum(counts.values()) != total or missing or unexpected:
    raise SystemExit("Shard is not the expected full-scale dataset. Do not train on the smoke/partial shard.")
PY

AUDIT="$OUT/research_shard_audit_v1.json"
if [[ -f "$AUDIT" ]]; then
  python - "$AUDIT" "$EXPECTED_TOTAL" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
if not p.get("complete") or p.get("episodes") != int(sys.argv[2]):
    raise SystemExit("Existing audit does not match the complete current shard; preserve it and choose a new audit path.")
print("Reusing verified audit:", sys.argv[1])
PY
else
  go2wm-audit-research --shard "$SHARD" --depth-size 64 --min-per-profile "$OOD_EACH" --output "$AUDIT"
fi

PROFILE="$OUT/storage_profile_v1.json"
if [[ ! -f "$PROFILE" ]]; then
  go2wm-profile-dataset --shard "$SHARD" --target-episodes "$EXPECTED_TOTAL" \
    --target-steps-per-episode "$STEPS" --output "$PROFILE"
else
  python - "$PROFILE" "$EXPECTED_TOTAL" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
if p.get("episode_count") != int(sys.argv[2]):
    raise SystemExit("Existing storage profile belongs to a different shard size.")
print("Reusing storage profile:", sys.argv[1])
PY
fi

EDA="$OUT/research_eda_v1.json"
if [[ ! -f "$EDA" ]]; then
  go2wm-eda --shard "$SHARD" --output "$EDA"
else
  python -m json.tool "$EDA" >/dev/null
  echo "Reusing EDA report: $EDA"
fi

# Create the split only once. If it exists, verify that it covers precisely
# the currently committed episodes with no leakage.
if [[ ! -f "$SPLIT" ]]; then
  go2wm-split --shard "$SHARD" --output "$SPLIT" --seed 2026 --infer-ood-from-metadata
else
  echo "Reusing existing frozen split: $SPLIT"
fi
python - "$SHARD" "$SPLIT" <<'PY'
import json,sys,h5py
from go2_wm.data import list_episodes
from go2_wm.splits import validate_manifest
shard,split_path=sys.argv[1],sys.argv[2]
manifest=json.load(open(split_path)); validate_manifest(manifest)
groups=manifest["splits"]
union=[eid for ids in groups.values() for eid in ids]
actual=set(list_episodes(shard))
if len(union)!=len(set(union)) or set(union)!=actual:
    raise SystemExit("Frozen split does not exactly cover the current shard; preserve it and create a new version.")
expected_ood={eid for eid in actual if eid.startswith("ood_")}
if set(groups.get("test_ood",[]))!=expected_ood:
    raise SystemExit("Frozen test_ood membership does not match OOD profile IDs.")
print(json.dumps({name:len(ids) for name,ids in groups.items()},indent=2))
PY

validate_checkpoint() {
  local checkpoint="$1" kind="$2"
  python - "$checkpoint" "$kind" "$SPLIT" <<'PY'
import json,sys,torch
path,kind,split_path=sys.argv[1:]
p=torch.load(path,map_location="cpu",weights_only=False)
expected={
 "mlp":"deterministic_action_conditioned_mlp",
 "jepa":"numeric_action_conditioned_jepa",
 "visual_jepa":"depth_action_conditioned_jepa",
}
if kind=="ensemble":
    if not isinstance(p.get("models"),list) or len(p["models"])!=5:
        raise SystemExit(f"Existing ensemble checkpoint has invalid members: {path}")
else:
    if p.get("model_type")!=expected[kind]:
        raise SystemExit(f"Existing {kind} checkpoint has model_type={p.get('model_type')!r}: {path}")
manifest=json.load(open(split_path))
stored=p.get("split_manifest")
if stored is None or stored.get("splits")!=manifest.get("splits"):
    raise SystemExit(f"Existing {kind} checkpoint uses a different split manifest: {path}")
print(f"Validated existing {kind} checkpoint: {path}")
PY
}

train_or_reuse() {
  local path="$1" kind="$2"; shift 2
  if [[ -f "$path" ]]; then
    validate_checkpoint "$path" "$kind"
  else
    "$@"
    validate_checkpoint "$path" "$kind"
  fi
}

train_or_reuse "$MLP" mlp go2wm-train-dynamics --shard "$SHARD" --split "$SPLIT" \
  --output "$MLP" --epochs 100 --batch-size 1024 --seed 2026

train_or_reuse "$ENS" ensemble go2wm-train-ensemble --shard "$SHARD" --split "$SPLIT" \
  --output "$ENS" --members 5 --epochs 50 --batch-size 1024 --seed 2026 --device "$DEVICE"

train_or_reuse "$JEPA" jepa go2wm-train-jepa --shard "$SHARD" --split "$SPLIT" \
  --output "$JEPA" --epochs 100 --batch-size 1024 --latent 128 --seed 2026

train_or_reuse "$VJEPA" visual_jepa go2wm-train-visual-jepa --shard "$SHARD" --split "$SPLIT" \
  --output "$VJEPA" --epochs "${VISUAL_EPOCHS:-60}" --batch-size 128 --latent 128 --seed 2026

evaluate_or_reuse() {
  local output="$1" split_name="$2"; shift 2
  if [[ -f "$output" ]]; then
    python - "$output" "$split_name" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
if p.get("split") != sys.argv[2]:
    raise SystemExit(f"Existing evaluation report has wrong split: {sys.argv[1]}")
print("Reusing evaluation report:",sys.argv[1])
PY
  else
    "$@"
    python -m json.tool "$output" >/dev/null
  fi
}

ID_REPORT="$OUT/matched_test_id_v1.json"
OOD_REPORT="$OUT/matched_test_ood_v1.json"
evaluate_or_reuse "$ID_REPORT" test_id go2wm-matched-evaluation --shard "$SHARD" --split "$SPLIT" \
  --split-name test_id --mlp "$MLP" --ensemble "$ENS" --jepa "$JEPA" \
  --visual-jepa "$VJEPA" --device "$DEVICE" --output "$ID_REPORT"

evaluate_or_reuse "$OOD_REPORT" test_ood go2wm-matched-evaluation --shard "$SHARD" --split "$SPLIT" \
  --split-name test_ood --mlp "$MLP" --ensemble "$ENS" --jepa "$JEPA" \
  --visual-jepa "$VJEPA" --device "$DEVICE" --output "$OOD_REPORT"

HASHES="$OUT/research_artifact_hashes_v1.txt"
if [[ ! -f "$HASHES" ]]; then
  sha256sum "$MLP" "$ENS" "$JEPA" "$VJEPA" "$ID_REPORT" "$OOD_REPORT" > "$HASHES"
fi
echo "Training/matched evaluation complete. Reports: $ID_REPORT and $OOD_REPORT"
