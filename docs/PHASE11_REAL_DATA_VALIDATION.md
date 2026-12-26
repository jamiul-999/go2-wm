# Phase 11 — Real Go2 Dataset Validation

## Scope and claim boundary

Primary external dataset: [Quadruped-SLAM / QuadSLAM](https://github.com/EN3D-Lab/Quadruped-SLAM-dataset), recorded on a physical Unitree Go2. The published dataset describes 22 indoor/outdoor/semi-outdoor sequences. Its ROS1 /low_state stream contains IMU and motor state, while /sport_mode_state contains measured velocity, gait and other state. The dataset also provides LiDAR and Leica TS60 total-station trajectory ground truth.

**Action limitation:** the public README does not document a verified, synchronized high-level velocity-command stream. This pipeline does not decode the wireless-remote byte array and does not substitute measured velocity for a command. The primary QuadSLAM evaluation is therefore a matched-input, 30-D proprioceptive state-only transfer diagnostic. It supplements Phases 5–10; it does not validate real-world action-conditioned MPC regret.

## Frozen shared state schema

30 features, in this order:
1. Body-frame IMU angular velocity (3), rad/s.
2. Projected gravity in body coordinates (3), dimensionless.
3. Joint positions (12), rad.
4. Joint velocities (12), rad/s.

The simulator side is built from raw saved ground truth, not the policy's scaled/relative 44-D observation: world-frame base angular velocity is rotated into the body frame using the saved base quaternion; gravity is projected into the body frame; raw absolute joint positions and velocities are reordered by the recorded joint names. This avoids comparing normalized policy features with physical SI/radian measurements. The exact feature construction is in src/go2_wm/phase11.py.

Joint order expected by the first adapter: FR hip/thigh/calf, FL hip/thigh/calf, RR hip/thigh/calf, RL hip/thigh/calf. The extractor uses the first 12 motorState entries according to the Unitree Go2 SDK ordering. Confirm this against the installed dataset message definition and a sample bag before treating values as comparable. Reorder explicitly if the source differs.

## Acquire and extract QuadSLAM

The dataset repository README links the ROS1 bag files. Download one sequence first; the README reports Road00 is 12.1 GB. Do not download all 22 sequences before the single-sequence extraction and QC pass. Check the dataset repository's current license and citation terms before research use or redistribution; do not rehost the raw bag files.

The extractor requires a sourced ROS1 Noetic environment with rosbag and a generated unitree_legged_msgs package whose definitions/MD5s match the bag. The public dataset repository currently documents the message schema but does not itself provide a ROS package in its file tree; obtain the matching definitions from the dataset authors or their referenced legkilo source. Do not invent message definitions. It reads only /low_state. LiDAR and /sport_mode_state are not required for the first proprioceptive experiment. The extractor prefers the dataset-added LowState.time field when available and falls back to the ROS bag record timestamp. Confirm the embedded field's units from the message definition; the adapter assumes seconds. Samples are downsampled to 50 Hz to match the simulator's 0.02-second control interval.

~~~bash
mkdir -p outputs/phase11/raw
BAG_SHA256=$(sha256sum /data/QuadSLAM/Road00.bag | cut -d' ' -f1)
python scripts/phase11_extract_quadslam_ros1.py \
  --bag /data/QuadSLAM/Road00.bag \
  --output outputs/phase11/raw/road00_50hz.npz \
  --topic /low_state --target-hz 50 --quaternion-order wxyz \
  --bag-sha256 "$BAG_SHA256"

python scripts/phase11_import_real.py \
  --npz outputs/phase11/raw/road00_50hz.npz \
  --metadata outputs/phase11/raw/road00_50hz.json \
  --episode-id quadslam_road00 \
  --output outputs/phase11/quadslam_real.h5
~~~

The converter requires ground_truth__base_pose_w, ground_truth__base_velocity_w, ground_truth__joint_pos, ground_truth__joint_vel and their next-state counterparts in each source rollout NPZ. If these fields are absent, the shared 30-D simulator reference cannot be built from that rollout. The extractor expects imu.quaternion, imu.gyroscope, motorState[i].q and motorState[i].dq (with common aliases for gyro/quaternion). If the message definition uses different names, stop and adapt the mapping; do not silently substitute fields. The quaternion default is wxyz; verify it from the source message definition. Verify the projected-gravity sign on a stationary upright segment before accepting the sequence.

## Prepare the matched simulator reference

Use the same simulator episodes and frozen episode split as Phases 5–10. The updated converter now preserves raw simulator pose, velocity and joint arrays. Reconvert the source rollout NPZ files before preparing this shard; if they lack the raw ground-truth keys, rerun the numeric rollout recorder with the existing PPO checkpoint (do not retrain PPO):

~~~bash
mapfile -t NPZS < <(find outputs/phase3_id outputs/phase3_ood_low_friction -name go2_rollout.npz -type f | sort)
IDS=()
for f in "${NPZS[@]}"; do
  if [[ "$f" == *phase3_ood_low_friction* ]]; then IDS+=("ood_$(basename "$(dirname "$f")")")
  else IDS+=("id_$(basename "$(dirname "$f")")"); fi
done
go2wm-convert-rollouts --inputs "${NPZS[@]}" --output outputs/go2_episodes_phase11.h5 \
  --episode-ids "${IDS[@]}"

python -m go2_wm.phase11 prepare-sim \
  --shard outputs/go2_episodes_phase11.h5 \
  --output outputs/phase11/sim_shared_30d.h5

python -m go2_wm.phase11 train-state \
  --shard outputs/phase11/sim_shared_30d.h5 \
  --split outputs/splits.json \
  --output checkpoints/phase11_state_only_30d.pt \
  --epochs 100 --seed 2026

python -m go2_wm.phase11 evaluate-sim \
  --sim-shard outputs/phase11/sim_shared_30d.h5 --split outputs/splits.json \
  --split-name test_id --checkpoint checkpoints/phase11_state_only_30d.pt \
  --output outputs/phase11/sim_test_id.json
python -m go2_wm.phase11 evaluate-sim \
  --sim-shard outputs/phase11/sim_shared_30d.h5 --split outputs/splits.json \
  --split-name test_ood --checkpoint checkpoints/phase11_state_only_30d.pt \
  --output outputs/phase11/sim_test_ood.json
~~~

This trains an action-marginalized state-only reference on the simulator. It is intentionally not the action-conditioned MLP, ensemble or JEPA model used in the main research question. It answers the narrower transfer question that the public physical data can support: how well do shared proprioceptive transitions learned in simulation predict observed physical Go2 transitions without a verified action input?

## Evaluate

~~~bash
python -m go2_wm.phase11 evaluate-real \
  --real-shard outputs/phase11/quadslam_real.h5 \
  --checkpoint checkpoints/phase11_state_only_30d.pt \
  --output outputs/phase11/quadslam_transfer.json
~~~

Report one-step state-delta RMSE/MAE, per-feature-group error (gyro, gravity, joint position, joint velocity), open-loop rollout error at 1/5/10/25 steps, per-sequence sample count and median sampling interval. Preserve source sequence, source URL, license/citation, bag SHA-256, extraction version, target rate, joint order, timestamp convention and feature schema in the experiment log.

## Data integrity gates

Before a sequence enters the final evaluation:
- verify it is a physical Go2 recording, not simulated or retargeted data;
- record source URL, license/citation, bag filename and SHA-256;
- inspect message definitions and confirm motor indices/joint order;
- check monotonic timestamps, duplicates, gaps and target sampling interval;
- verify quaternion ordering and projected-gravity sign on stationary upright data;
- check gyro/joint units, finite values, plausible ranges and sensor saturation;
- inspect distributions and annotate falls, recovery, stairs and terrain without silently deleting difficult segments;
- hold out complete sequences; never split adjacent timesteps randomly;
- tune only on training/validation simulation data, not the final physical test sequence.

The importer rejects non-finite arrays, misaligned lengths, non-monotonic timestamps and gaps above the configured continuity limit. It does not infer units, calibrate sensors or repair bad data.

## Complementary Go2 sources

- [Unitree Go2 Quadruped State Estimation (Zenodo)](https://zenodo.org/records/19336009): ROS2 bags with joint states, IMU, contact and indoor Vicon / outdoor navigation topics. Add a separate ROS2 adapter only after its message definitions, frames and action semantics are verified.
- [realworld_go2_task0 (Hugging Face)](https://huggingface.co/datasets/nullPointerExcept1on/realworld_go2_task0): real Go2 RGB-D/video and a 3-D velocity-like action field at 10 FPS, but its published 7-D state does not include 12 joint positions/velocities. It is not concatenated into this 30-D experiment.

## What Phase 11 does not prove

This is observed-trajectory state-only transfer evidence. Public logged data do not supply counterfactual outcomes for unexecuted commands. They cannot establish real-world finite-set regret, closed-loop planner intervention utility, physical safety or deployment. Those require controlled robot experiments with a verified command interface and suitable safety supervision.
