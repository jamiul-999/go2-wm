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
- The stock Go2 flat task exposes proprioceptive state and the foot contact
  sensor used by the project. It does **not** currently configure an RGB/depth
  camera. The collector therefore records no visual stream; it never fabricates
  images to satisfy a multimodal schema.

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

python $WM/scripts/phase4_collect_mjlab.py \\
  --simulator-root "$PWD" --checkpoint "$POLICY" \\
  --output "$SHARD" --manifest "$MANIFEST" \\
  --profile train_randomized --episodes 10 --steps 1000 --seed 20000
```

Inspect elapsed time, HDF5 size, transitions per second, simulator stability,
and the manifest. Then append additional batches with **new seed ranges**. For
example, after the first 10 episodes, the next batch can use
`--episodes 40 --seed 20010`. The stable episode IDs and HDF5 resume logic skip
episodes already committed.

Add OOD episodes to the same new shard so their metadata is preserved:

```bash
python $WM/scripts/phase4_collect_mjlab.py \\
  --simulator-root "$PWD" --checkpoint "$POLICY" \\
  --output "$SHARD" --manifest "$MANIFEST" \\
  --profile ood_low_friction --episodes 20 --steps 1000 --seed 90000

python $WM/scripts/phase4_collect_mjlab.py \\
  --simulator-root "$PWD" --checkpoint "$POLICY" \\
  --output "$SHARD" --manifest "$MANIFEST" \\
  --profile ood_com_shift --episodes 20 --steps 1000 --seed 91000
```

The available profiles are `nominal`, `train_randomized`,
`ood_low_friction`, and `ood_com_shift`. The first collection pass should
be used to measure actual storage and simulator throughput; the 500–1,000
episode target is a configurable research target, not a claim that Kaggle will
finish it within a fixed time. Do not launch concurrent writers on one HDF5
shard.

The writer publishes each episode through a pending HDF5 group and only exposes
it under its stable ID after the arrays and metadata are flushed. If a process
stops after the HDF5 commit but before the JSONL manifest append, the next
resumable run repairs the missing manifest row from HDF5 metadata.

## Validate and split by episode

```bash
go2wm-validate --shard "$SHARD"
go2wm-eda --shard "$SHARD" \
  --output "$WM/outputs/research/go2_research_eda_v1.json"
go2wm-split --shard "$SHARD" \\
  --output "$WM/outputs/research/go2_research_split_v1.json" \\
  --seed 2026 --infer-ood-from-metadata
```

Split membership is episode-level. Collection profiles marked `ood_*` are
held out as `test_ood`; all other profiles are divided into train, validation,
and ID test. Keep this split file immutable for all models in one experiment.

## Train the three matched world-model baselines

Use new, versioned checkpoint names. Training commands refuse to overwrite an
existing checkpoint.

```bash
go2wm-train-dynamics --shard "$SHARD" \\
  --split "$WM/outputs/research/go2_research_split_v1.json" \\
  --output "$WM/checkpoints/research_dynamics_v1.pt"

go2wm-train-ensemble --shard "$SHARD" \\
  --split "$WM/outputs/research/go2_research_split_v1.json" \\
  --output "$WM/checkpoints/research_ensemble_v1.pt" \\
  --members 5 --epochs 50

go2wm-train-jepa --shard "$SHARD" \\
  --split "$WM/outputs/research/go2_research_split_v1.json" \\
  --output "$WM/checkpoints/research_jepa_v1.pt" \\
  --epochs 100 --latent 128
```

The current JEPA implementation is numeric/proprioceptive, not a visual JEPA.
Do not describe it as trained on depth or RGB.

Evaluate the same episode IDs and logged high-level command sequences:

```bash
go2wm-matched-evaluation --shard "$SHARD" \\
  --split "$WM/outputs/research/go2_research_split_v1.json" \\
  --split-name test_id \\
  --mlp "$WM/checkpoints/research_dynamics_v1.pt" \\
  --ensemble "$WM/checkpoints/research_ensemble_v1.pt" \\
  --jepa "$WM/checkpoints/research_jepa_v1.pt" \\
  --output "$WM/outputs/research/matched_id_v1.json"

```

Repeat with `--split-name test_ood` and a different output path. This evaluator
reports one-step state/reward errors, state-group errors, autoregressive
open-loop state errors, cumulative reward errors, and checkpoint hashes. It is
not a closed-loop planner benchmark.

## Simulator oracle and finite-candidate regret

Create candidate sets separately for each split and model. Use the same
candidate count, horizon, decision stride, and seeds when comparing models.
Start with a small oracle batch to verify replay before scaling.

Example for the ensemble on the training split:

```bash
go2wm-plan-decisions --shard "$SHARD" \\
  --checkpoint "$WM/checkpoints/research_ensemble_v1.pt" \\
  --model ensemble --split "$WM/outputs/research/go2_research_split_v1.json" \\
  --split-name train --candidates 16 --horizon 10 --stride 100 \\
  --output "$WM/outputs/research/ensemble_train_decisions_v1.jsonl"

python "$WM/scripts/phase8_run_oracle_jsonl.py" \\
  --decisions "$WM/outputs/research/ensemble_train_decisions_v1.jsonl" \\
  --output "$WM/outputs/research/ensemble_train_oracle_v1.jsonl"
```

Repeat for validation, `test_id`, and `test_ood`, and for each model whose
decision-regret performance is being compared. Use separate output files.
Oracle JSONL execution is resumable; it verifies the source replay state and
all finite candidate costs before appending a label. Attach oracle outcomes
only after complete coverage:

```bash
go2wm-attach-oracle \\
  --decisions "$WM/outputs/research/ensemble_train_decisions_v1.jsonl" \\
  --oracle "$WM/outputs/research/ensemble_train_oracle_v1.jsonl" \\
  --output "$WM/outputs/research/ensemble_train_labeled_v1.jsonl"
```

Use one unique output path per split and model. Combine the four completed
labeled split files into a new, versioned JSONL file before risk training; do
not use shell redirection to overwrite an earlier artifact.

The regret target is finite-candidate regret:
`simulator_cost(selected_by_model) - min(simulator_cost(candidate))`.
It is not a global optimum over all possible actions. Select the tolerance
epsilon from validation regret only, or declare a fixed epsilon before test
evaluation.

## Train the pre-decision risk estimator and run closed-loop MPC

Train the classifier only after you have labeled train and validation
decisions. The feature function uses current state and candidate/model
diagnostics; it does not read oracle costs, future residuals, or regret targets.

After oracle-labeling held-out OOD decisions, evaluate the frozen risk model on
the OOD split; do not refit its threshold on test data:

```bash
go2wm-train-risk evaluate \
  --decisions "$WM/outputs/research/ensemble_ood_labeled_v1.jsonl" \
  --split "$WM/outputs/research/go2_research_split_v1.json" \
  --checkpoint "$WM/checkpoints/research_risk_v1.json" \
  --split-name test_ood \
  --output "$WM/outputs/research/risk_ood_v1.json"
```

```bash
go2wm-train-risk train \\
  --decisions "$WM/outputs/research/ensemble_all_labeled_v1.jsonl" \\
  --split "$WM/outputs/research/go2_research_split_v1.json" \\
  --output "$WM/checkpoints/research_risk_v1.json"
```

Run standard CEM and risk-aware CEM on the same environment profile, seeds,
model, candidate budget, and horizon:

```bash
go2wm-run-mpc --model ensemble \\
  --world-model "$WM/checkpoints/research_ensemble_v1.pt" \\
  --controller-checkpoint "$POLICY" --planner standard \\
  --profile ood_low_friction --episodes 5 --max-steps 300 \\
  --horizon 10 --population 128 --elites 16 --iterations 4 --seed 45000 \\
  --output "$WM/outputs/research/mpc_standard_ood_v1.json"

go2wm-run-mpc --model ensemble \\
  --world-model "$WM/checkpoints/research_ensemble_v1.pt" \\
  --controller-checkpoint "$POLICY" --planner risk_aware \\
  --risk-checkpoint "$WM/checkpoints/research_risk_v1.json" \\
  --profile ood_low_friction --episodes 5 --max-steps 300 \\
  --horizon 10 --population 128 --elites 16 --iterations 4 --seed 45000 \\
  --output "$WM/outputs/research/mpc_risk_aware_ood_v1.json"
```

The risk-aware controller uses the validation-selected probability threshold.
When it fires, it reruns CEM with an uncertainty penalty before executing the
first command, then reobserves and replans. This is an experimental risk
intervention, not a safety guarantee. Verify calibration and distribution
match between the oracle decision protocol and runtime candidate population
before interpreting its performance.

## Scope boundaries

- RGB/depth capture is not implemented because the pinned stock Go2 task does
  not configure a camera sensor. A later visual dataset requires a verified
  camera configuration, renderer API, timestamps, and capture integration.
- The numeric JEPA model is not a visual JEPA.
- A simulator oracle over a finite candidate set is not global action optimality.
- The generic MPC code becomes simulator-integrated only when run through this
  pinned adapter in Kaggle; passing CI does not prove that integration.
- Real-robot data, sim-to-real control, and deployment require a physical Go2
  and a separate safety protocol.
