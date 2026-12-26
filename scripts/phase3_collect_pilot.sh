#!/usr/bin/env bash
# Collect independent Go2 simulation episodes without retraining the PPO controller.
set -euo pipefail
: "${UNITREE_MJLAB_DIR:?Set UNITREE_MJLAB_DIR to the pinned unitree_rl_mjlab checkout}"
: "${GO2_WM_DIR:?Set GO2_WM_DIR to this repository checkout}"
: "${CHECKPOINT:?Set CHECKPOINT to the existing go2_policy.pt from Phase 1}"
OUT_ROOT="${OUT_ROOT:-$GO2_WM_DIR/outputs/phase3_rollouts}"
N_EPISODES="${N_EPISODES:-20}"
STEPS="${STEPS:-1500}"
BASE_SEED="${BASE_SEED:-3000}"
TASK="${TASK:-Unitree-GO2-Flat}"
DOMAIN_CONFIG="${DOMAIN_CONFIG:-}"
mkdir -p "$OUT_ROOT"
domain_args=()
if [[ -n "$DOMAIN_CONFIG" ]]; then
  [[ -f "$DOMAIN_CONFIG" ]] || { echo "Missing DOMAIN_CONFIG: $DOMAIN_CONFIG" >&2; exit 2; }
  domain_args+=(--domain-config "$DOMAIN_CONFIG")
fi
[[ -f "$CHECKPOINT" ]] || { echo "Missing checkpoint: $CHECKPOINT" >&2; exit 2; }
for ((i=0; i<N_EPISODES; i++)); do
  seed=$((BASE_SEED+i))
  episode_dir=$(printf '%s/episode_%04d' "$OUT_ROOT" "$i")
  if [[ -f "$episode_dir/go2_rollout.npz" && -f "$episode_dir/rollout_manifest.json" ]]; then
    echo "Skipping existing complete episode $episode_dir"
    continue
  fi
  mkdir -p "$episode_dir"
  echo "Collecting episode $((i+1))/$N_EPISODES (seed=$seed)"
  (cd "$UNITREE_MJLAB_DIR" && python "$GO2_WM_DIR/scripts/phase1_rollout.py" \
    --checkpoint "$CHECKPOINT" --out "$episode_dir" --task "$TASK" --steps "$STEPS" --seed "$seed" "${domain_args[@]}")
done
echo "Rollout collection complete: $OUT_ROOT"
