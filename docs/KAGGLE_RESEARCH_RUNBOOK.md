# Research-scale Kaggle runbook

This guide starts a **new** research shard. It does not replace the pilot data,
checkpoints, or completed oracle records.

## Runtime contract

- Run from the Unitree checkout at commit
  `9a8e1313c762e7f21ca9543950c8323a7d24e230`.
- Use the existing Go2 PPO controller checkpoint and verify its SHA-256.
- Keep the already-installed Kaggle stack; do not upgrade Mjlab, MuJoCo-Warp,
  Warp, RSL-RL, Torch, CUDA, or Python during this experiment.
- The planner model state is 44-D (actor observation indices `[0:6] + [9:47]`).
  The planner action is the 3-D high-level body-frame twist
  `[vx, vy, yaw_rate]`. PPO motor actions are stored separately.
- The stock Go2 flat task has no camera in its robot XML. The research-scale
  collector enables a body-mounted 64×64 RGB and depth camera through the
  pinned Mjlab CameraSensor API. Depth-only collection remains an ablation.
- Raw accelerometer/gyro values, foot contact/air-time signals and simulator
  ground truth are stored separately from the 44-D planner observation.
- Camera frames are timestamped asynchronous streams. Invalid depth pixels are
  stored as zero with a separate binary `depth_valid` mask.

## Install the project into the already-running Kaggle environment

Use your existing directories; these commands do not delete or reset anything.

```bash
cd /kaggle/working
python -m pip install -e /kaggle/working/go2-wm --no-deps
cd /kaggle/working/unitree_rl_mjlab
git rev-parse HEAD
sha256sum /kaggle/working/go2_phase1_artifacts/go2_policy.pt
```

Confirm the Git commit and checkpoint hash match the expected provenance in the
existing project handoff before collecting.

## Collection: smoke-test, then scale

Use a **new path** for the research shard:

```bash
export WM=/kaggle/working/go2-wm
export POLICY=/kaggle/working/go2_phase1_artifacts/go2_policy.pt
export SHARD=$WM/outputs/research/go2_research_v1.h5
export MANIFEST=$WM/outputs/research/go2_research_v1.manifest.jsonl
export SPLIT=$WM/outputs/research/go2_research_split_v1.json

bash "$WM/scripts/phase4_collect_research_scale.sh" smoke
go2wm-validate --shard "$SHARD"
go2wm-audit-research --shard "$SHARD" --depth-size 64 --min-per-profile 1 \
  --modality rgbd --sync-tolerance 0.051 \
  --output "$WM/outputs/research/research_shard_smoke_audit_v1.json"
go2wm-profile-dataset --shard "$SHARD" --target-episodes 500 --target-steps-per-episode 1000 \
  --output "$WM/outputs/research/storage_profile_smoke_v1.json"

# Proceed only after the smoke audit passes and camera/randomization values are inspected.
bash "$WM/scripts/phase4_collect_research_scale.sh" full
```

Inspect elapsed time, HDF5 size, transitions per second, simulator stability,
and the manifest. Then append additional batches with **new seed ranges**. For
example, after the first 10 episodes, the next batch can use
`--episodes 40 --seed 20010`. Resume skips an episode only when its canonical
collection-spec fingerprint matches the simulator, controller, camera,
randomization and collection configuration stored with that episode. An ID
collision with mismatched provenance is an error.

Add OOD episodes to the same new shard so their metadata is preserved:

```bash
python $WM/scripts/phase4_collect_mjlab.py \
  --simulator-root "$PWD" --checkpoint "$POLICY" \
  --output "$SHARD" --manifest "$MANIFEST" \
  --profile ood_low_friction --episodes 20 --steps 1000 --seed 90000

python $WM/scripts/phase4_collect_mjlab.py \
  --simulator-root "$PWD" --checkpoint "$POLICY" \
  --output "$SHARD" --manifest "$MANIFEST" \
  --profile ood_com_shift --episodes 20 --steps 1000 --seed 91000

python $WM/scripts/phase4_collect_mjlab.py \
  --simulator-root "$PWD" --checkpoint "$POLICY" \
  --output "$SHARD" --manifest "$MANIFEST" \
  --profile ood_mass_scale --episodes 20 --steps 1000 --seed 92000

python $WM/scripts/phase4_collect_mjlab.py \
  --simulator-root "$PWD" --checkpoint "$POLICY" \
  --output "$SHARD" --manifest "$MANIFEST" \
  --profile ood_actuator_shift --episodes 20 --steps 1000 --seed 93000
```

The default full-scale schedule is 320 randomized ID episodes plus 20 episodes
for each of nine OOD profiles (180 OOD total), giving 500 episodes and up to
500,000 transitions. All profiles use the same 64×64 depth stream so visual and
numeric models are evaluated on matched episodes. Set `ID_EPISODES`,
`OOD_EPISODES_PER_PROFILE`, `STEPS`, `CAMERA_SIZE`, or `CAMERA_INTERVAL`
to change the schedule. Smoke seed ranges are subsets of full ranges and will
be skipped by resume. Measure throughput/storage on Kaggle; do not assume the
full run will finish within a fixed time. Do not launch concurrent HDF5 writers.

The writer publishes each episode through a pending HDF5 group and only exposes
it under its stable ID after the arrays and metadata are flushed. If a process
stops after the HDF5 commit but before the JSONL manifest append, the next
resumable run repairs the missing manifest row from HDF5 metadata.

## Profile storage before scaling, then validate and split by episode

```bash
go2wm-profile-dataset --shard "$SHARD" --target-episodes 500 \
  --target-steps-per-episode 1000 \
  --output "$WM/outputs/research/storage_profile_v1.json"
```


```bash
go2wm-validate --shard "$SHARD"
go2wm-eda --shard "$SHARD" \
  --output "$WM/outputs/research/go2_research_eda_v1.json"
go2wm-split --shard "$SHARD" \
  --output "$WM/outputs/research/go2_research_split_v1.json" \
  --seed 2026 --infer-ood-from-metadata
```

Split membership is episode-level. Collection profiles marked `ood_*` are
held out as `test_ood`; all other profiles are divided into train, validation,
and ID test. Keep this split file immutable for all models in one experiment.

## Train the three matched world-model baselines

Use new, versioned checkpoint names. Training commands refuse to overwrite an
existing checkpoint.

```bash
go2wm-train-dynamics --shard "$SHARD" \
  --split "$WM/outputs/research/go2_research_split_v1.json" \
  --output "$WM/checkpoints/research_dynamics_v1.pt"

go2wm-train-ensemble --shard "$SHARD" \
  --split "$WM/outputs/research/go2_research_split_v1.json" \
  --output "$WM/checkpoints/research_ensemble_v1.pt" \
  --members 5 --epochs 50

go2wm-train-jepa --shard "$SHARD" \
  --split "$WM/outputs/research/go2_research_split_v1.json" \
  --output "$WM/checkpoints/research_jepa_v1.pt" \
  --epochs 100 --latent 128
```

The current JEPA implementation is numeric/proprioceptive, not a visual JEPA.
Do not describe it as trained on depth or RGB.

Evaluate the same episode IDs and logged high-level command sequences:

```bash
go2wm-matched-evaluation --shard "$SHARD" \
  --split "$WM/outputs/research/go2_research_split_v1.json" \
  --split-name test_id \
  --mlp "$WM/checkpoints/research_dynamics_v1.pt" \
  --ensemble "$WM/checkpoints/research_ensemble_v1.pt" \
  --jepa "$WM/checkpoints/research_jepa_v1.pt" \
  --output "$WM/outputs/research/matched_id_v1.json"

```

Repeat with `--split-name test_ood` and a different output path. This evaluator
reports one-step state/reward errors, state-group errors, autoregressive
open-loop state errors, cumulative reward errors, and checkpoint hashes. It is
not a closed-loop planner benchmark.

## Simulator oracle and finite-candidate regret

Use common-candidate comparison to score the same initial states and candidate
action arrays across models. Keep this separate from model-specific CEM
candidate generation. Start with a small simulator replay batch. Report the
minimum only over each finite candidate set; it is not a global optimum.

Example for the ensemble on the training split:

```bash
go2wm-plan-decisions --shard "$SHARD" \
  --checkpoint "$WM/checkpoints/research_ensemble_v1.pt" \
  --model ensemble --split "$WM/outputs/research/go2_research_split_v1.json" \
  --split-name train --candidates 16 --horizon 10 --stride 100 \
  --candidate-generator cem --elites 4 --iterations 3 \
  --output "$WM/outputs/research/ensemble_train_decisions_v1.jsonl"

python "$WM/scripts/phase8_run_oracle_jsonl.py" \
  --decisions "$WM/outputs/research/ensemble_train_decisions_v1.jsonl" \
  --output "$WM/outputs/research/ensemble_train_oracle_v1.jsonl"
```

Repeat for validation, `test_id`, and `test_ood`, and for each model whose
decision-regret performance is being compared. Use separate output files.
Oracle JSONL execution is resumable by a fingerprint over each decision state,
candidate array, replay context and provenance. It validates finite candidate
costs, rejects conflicting rows, flushes each result, and removes only an
unterminated tail after interruption. These are finite-candidate simulator
replay references. Seed-plus-command-prefix reconstruction does not snapshot
every hidden MuJoCo/controller/RNG state, so do not call these exact ground
truth labels without separate replay-fidelity evidence. Attach outcomes only
after complete coverage:

```bash
go2wm-attach-oracle \
  --decisions "$WM/outputs/research/ensemble_train_decisions_v1.jsonl" \
  --oracle "$WM/outputs/research/ensemble_train_oracle_v1.jsonl" \
  --output "$WM/outputs/research/ensemble_train_labeled_v1.jsonl"
```

Use one unique output path per split and model. After attaching oracle
labels to all four splits, merge only files from the **same model architecture**.
The merger rejects duplicate decision IDs, missing oracle labels, inconsistent
candidate arrays and mixed architectures:

```bash
go2wm-merge-jsonl \
  --input "$WM/outputs/research/ensemble_train_labeled_v1.jsonl" \
  --input "$WM/outputs/research/ensemble_validation_labeled_v1.jsonl" \
  --input "$WM/outputs/research/ensemble_test_id_labeled_v1.jsonl" \
  --input "$WM/outputs/research/ensemble_test_ood_labeled_v1.jsonl" \
  --expected-model ensemble --min-rows 20 \
  --output "$WM/outputs/research/ensemble_all_labeled_v1.jsonl"
```

Risk training filters episodes using the frozen split manifest: it fits on
train episodes, selects regret epsilon and probability threshold on validation,
and never fits on test-ID/OOD records. Keep a separate merged file and risk
checkpoint for each model architecture. Do not use shell redirection to
overwrite an earlier artifact.

The regret target is finite-candidate regret:
`simulator_cost(selected_by_model) - min(simulator_cost(candidate))`.
It is not a global optimum over all possible actions. Select the tolerance
epsilon from validation regret only, or declare a fixed epsilon before test
evaluation.

## Train the pre-decision risk estimator and run closed-loop MPC

Train the classifier only after you have labeled train and validation
decisions. The feature function uses current state and candidate/model
diagnostics; it does not read oracle costs, future residuals, or regret targets.

Train the architecture-specific risk estimator first. It fits on train
episodes and selects thresholds using validation episodes; test-ID and OOD
decisions are not used to fit.

```bash
go2wm-train-risk train \
  --decisions "$WM/outputs/research/ensemble_all_labeled_v1.jsonl" \
  --split "$WM/outputs/research/go2_research_split_v1.json" \
  --output "$WM/checkpoints/research_risk_v1.json"

go2wm-train-risk evaluate \
  --decisions "$WM/outputs/research/ensemble_test_id_labeled_v1.jsonl" \
  --split "$WM/outputs/research/go2_research_split_v1.json" \
  --checkpoint "$WM/checkpoints/research_risk_v1.json" \
  --split-name test_id --output "$WM/outputs/research/risk_test_id_v1.json"

go2wm-train-risk evaluate \
  --decisions "$WM/outputs/research/ensemble_test_ood_labeled_v1.jsonl" \
  --split "$WM/outputs/research/go2_research_split_v1.json" \
  --checkpoint "$WM/checkpoints/research_risk_v1.json" \
  --split-name test_ood --output "$WM/outputs/research/risk_test_ood_v1.json"
```

Run standard CEM and risk-aware CEM on the same environment profile, seeds,
model, candidate budget, and horizon:

```bash
go2wm-run-mpc --model ensemble \
  --world-model "$WM/checkpoints/research_ensemble_v1.pt" \
  --controller-checkpoint "$POLICY" --planner standard \
  --profile ood_low_friction --episodes 5 --max-steps 300 \
  --horizon 10 --population 128 --elites 16 --iterations 4 --seed 45000 \
  --output "$WM/outputs/research/mpc_standard_ood_v1.json"

go2wm-run-mpc --model ensemble \
  --world-model "$WM/checkpoints/research_ensemble_v1.pt" \
  --controller-checkpoint "$POLICY" --planner risk_aware \
  --risk-checkpoint "$WM/checkpoints/research_risk_v1.json" \
  --profile ood_low_friction --episodes 5 --max-steps 300 \
  --horizon 10 --population 128 --elites 16 --iterations 4 --seed 45000 \
  --output "$WM/outputs/research/mpc_risk_aware_ood_v1.json"
```

The risk-aware controller uses the validation-selected probability threshold.
When it fires, it reruns CEM with an uncertainty penalty before executing the
first command, then reobserves and replans. This is an experimental risk
intervention, not a safety guarantee. Verify calibration and distribution
match between the oracle decision protocol and runtime candidate population
before interpreting its performance.

## Scope boundaries

- Opt-in RGB/depth stream capture has been implemented against the documented
  pinned Mjlab CameraSensor API, but it has **not yet been executed on the user's
  exact Kaggle runtime**. Treat it as integration-unverified until a short
  camera-enabled simulator smoke episode passes there.
- Numeric JEPA and depth-conditioned visual JEPA are separate architectures.
  A visual checkpoint exists only after real depth collection and successful
  visual-model training.
- A simulator oracle over a finite candidate set is not global action optimality.
- The generic MPC code becomes simulator-integrated only when run through this
  pinned adapter in Kaggle; passing CI does not prove that integration.
- Real-robot data, sim-to-real control, and deployment require a physical Go2
  and a separate safety protocol.


## Planner sensor OOD and missing-modality ablations

The low-level PPO controller continues to receive clean simulator observations.
The optional corruption profiles affect only the 44-D high-level planner input.
Their settings and source-observation timestamps are stored in HDF5 and carried
into oracle replay, so the same measurement stream is replayed when evaluating
candidate sequences.

Use held-out episodes for each observation condition:

```bash
python "$WM/scripts/phase4_collect_mjlab.py" --simulator-root "$PWD" \
  --checkpoint "$POLICY" --output "$SHARD" --manifest "$MANIFEST" \
  --profile ood_sensor_noise --episodes 10 --steps 1000 --seed 94000

python "$WM/scripts/phase4_collect_mjlab.py" --simulator-root "$PWD" \
  --checkpoint "$POLICY" --output "$SHARD" --manifest "$MANIFEST" \
  --profile ood_observation_delay --episodes 10 --steps 1000 --seed 95000

python "$WM/scripts/phase4_collect_mjlab.py" --simulator-root "$PWD" \
  --checkpoint "$POLICY" --output "$SHARD" --manifest "$MANIFEST" \
  --profile ood_joint_position_dropout --episodes 10 --steps 1000 --seed 96000
```

The noise profile adds Gaussian noise to planner base-angular-velocity,
joint-position and joint-velocity groups. The delay profile uses three control
steps of observation delay. The dropout profile zeroes the joint-position
group. These controlled observation ablations are not hardware sensor-fault
emulation. Use the corresponding profile in `go2wm-run-mpc` for paired
closed-loop comparisons.


## Terrain and external-disturbance OOD

Two additional profiles preserve the 47-D flat-task PPO observation contract.
`ood_rough_terrain` keeps the flat Go2 actor observation and low-level policy,
but swaps the plane for the pinned Unitree rough-terrain generator. It randomizes
the generated terrain on reset. `ood_push_disturbance` adds an interval body
velocity perturbation to the flat task. The same profile flags are embedded in
oracle context and replayed with the same seed.

```bash
python "$WM/scripts/phase4_collect_mjlab.py" --simulator-root "$PWD" \
  --checkpoint "$POLICY" --output "$SHARD" --manifest "$MANIFEST" \
  --profile ood_rough_terrain --episodes 10 --steps 1000 --seed 97000 \
  --camera-depth --camera-size 64 --camera-interval 5

python "$WM/scripts/phase4_collect_mjlab.py" --simulator-root "$PWD" \
  --checkpoint "$POLICY" --output "$SHARD" --manifest "$MANIFEST" \
  --profile ood_push_disturbance --episodes 10 --steps 1000 --seed 98000
```

Terrain and push profiles are independent from mass/actuator/sensor OOD
profiles. Keep their episode IDs and splits separate; do not mix conditions
when claiming which shift causes a reliability change.


## Depth-conditioned JEPA model

The depth JEPA is a separate model type (`visual_jepa`), not a replacement for
the existing numeric JEPA. It uses the latest depth frame with timestamp no
later than the planner observation, fuses that image embedding with the 44-D
planner state, and learns action-conditioned next-latent, state-delta and reward
predictions with an EMA target encoder. During CEM rollouts, only the initial
depth-derived latent is provided; all later latent states are predicted by the
world model.

Train/evaluate after the depth stream is validated:

```bash
go2wm-train-visual-jepa --shard "$SHARD" --split "$SPLIT" \
  --output "$WM/checkpoints/research_visual_jepa_v1.pt" \
  --epochs 60 --batch-size 128 --latent 128 --seed 2026

go2wm-matched-evaluation --shard "$SHARD" --split "$SPLIT" \
  --split-name test_id \
  --mlp "$WM/checkpoints/research_dynamics_v1.pt" \
  --ensemble "$WM/checkpoints/research_ensemble_v1.pt" \
  --jepa "$WM/checkpoints/research_jepa_v1.pt" \
  --visual-jepa "$WM/checkpoints/research_visual_jepa_v1.pt" \
  --output "$WM/outputs/research/matched_with_visual_jepa_test_id_v1.json"
```

The visual JEPA action predictor uses MC dropout during planning to estimate
predictive spread. This is an uncertainty proxy, not a calibrated guarantee;
report calibration and compare risk-aware against non-risk-aware MPC before
making reliability claims. A visual-JEPA model must be used with
`--model visual_jepa` and camera-enabled closed-loop MPC.
