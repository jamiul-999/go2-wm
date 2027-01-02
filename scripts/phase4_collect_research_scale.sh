#!/usr/bin/env bash
# Resume-safe Go2 research collection; run from pinned Unitree checkout root.
set -euo pipefail
MODE="${1:-}"
[[ "$MODE" == "smoke" || "$MODE" == "full" ]] || { echo "Usage: $0 smoke|full" >&2; exit 2; }
WM="${WM:-/kaggle/working/go2-wm}"
POLICY="${POLICY:-/kaggle/working/go2_phase1_artifacts/go2_policy.pt}"
SHARD="${SHARD:-$WM/outputs/research/go2_research_v1.h5}"
MANIFEST="${MANIFEST:-$WM/outputs/research/go2_research_v1.manifest.jsonl}"
EXPECTED_SIM="${EXPECTED_SIMULATOR_COMMIT:-9a8e1313c762e7f21ca9543950c8323a7d24e230}"
EXPECTED_SHA="${EXPECTED_POLICY_SHA256:-7d068146cf952666268fe6cff2acc7affc15ab31b5acda7c3ba80c2b26451b23}"
STEPS="${STEPS:-1000}"; CAMERA_SIZE="${CAMERA_SIZE:-64}"; CAMERA_INTERVAL="${CAMERA_INTERVAL:-5}"
COMMAND_INTERVAL="${COMMAND_INTERVAL:-50}"; ID_EPISODES="${ID_EPISODES:-320}"
OOD_EACH="${OOD_EPISODES_PER_PROFILE:-20}"
[[ -f "$WM/scripts/phase4_collect_mjlab.py" && -f "$POLICY" && -f "$PWD/scripts/play.py" ]] || {
 echo "Missing repo, PPO checkpoint, or Unitree checkout root." >&2; exit 1; }
ACTUAL_SIM="$(git rev-parse HEAD)"; ACTUAL_SHA="$(sha256sum "$POLICY" | awk '{print $1}')"
[[ "$ACTUAL_SIM" == "$EXPECTED_SIM" ]] || { echo "Wrong simulator commit: $ACTUAL_SIM" >&2; exit 1; }
[[ "$ACTUAL_SHA" == "$EXPECTED_SHA" ]] || { echo "Wrong PPO checkpoint hash: $ACTUAL_SHA" >&2; exit 1; }
mkdir -p "$(dirname "$SHARD")" "$(dirname "$MANIFEST")"
collect() {
 local profile="$1" count="$2" seed="$3" started=$SECONDS
 echo "=== $profile episodes=$count steps=$STEPS seed=$seed ==="
 python "$WM/scripts/phase4_collect_mjlab.py" --simulator-root "$PWD" --checkpoint "$POLICY" \
  --checkpoint-sha256 "$EXPECTED_SHA" --output "$SHARD" --manifest "$MANIFEST" \
  --profile "$profile" --episodes "$count" --steps "$STEPS" --seed "$seed" \
  --command-interval "$COMMAND_INTERVAL" --camera-rgb --camera-depth \
  --camera-size "$CAMERA_SIZE" --camera-interval "$CAMERA_INTERVAL"
 echo "$profile elapsed_seconds=$((SECONDS-started))"
}
if [[ "$MODE" == "smoke" ]]; then
 collect train_randomized 2 20000
 collect ood_low_friction 1 90000
 collect ood_com_shift 1 91000
 collect ood_mass_scale 1 92000
 collect ood_actuator_shift 1 93000
 collect ood_sensor_noise 1 94000
 collect ood_observation_delay 1 95000
 collect ood_joint_position_dropout 1 96000
 collect ood_rough_terrain 1 97000
 collect ood_push_disturbance 1 98000
 echo "Smoke complete. Audit and inspect before '$0 full'."
else
 (( ID_EPISODES >= 3 && OOD_EACH >= 1 )) || { echo "Invalid episode counts" >&2; exit 2; }
 echo "Target: $ID_EPISODES ID + 9 x $OOD_EACH OOD = $((ID_EPISODES+9*OOD_EACH)) episodes."
 collect train_randomized "$ID_EPISODES" 20000
 collect ood_low_friction "$OOD_EACH" 90000
 collect ood_com_shift "$OOD_EACH" 91000
 collect ood_mass_scale "$OOD_EACH" 92000
 collect ood_actuator_shift "$OOD_EACH" 93000
 collect ood_sensor_noise "$OOD_EACH" 94000
 collect ood_observation_delay "$OOD_EACH" 95000
 collect ood_joint_position_dropout "$OOD_EACH" 96000
 collect ood_rough_terrain "$OOD_EACH" 97000
 collect ood_push_disturbance "$OOD_EACH" 98000
fi
