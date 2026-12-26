# Go2 World Model Reliability

**Research question:** When should a learned world model be trusted for model-based planning?

**Working title:** *When Should a World Model Be Trusted? Decision-Aware Error Recognition for Model-Based RL Planning*

The main platform is the **Unitree Go2 quadruped** in the official [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) simulation stack. The project studies whether pre-decision model features can identify predictions likely to change MPC action rankings and cause decision regret.

## Research pipeline

| Phase | Purpose | Repository status |
|---|---|---|
| 1. Simulator bring-up | Verify Go2 task, controller, observations/actions, logging | Adapter contract and smoke-test scaffold; requires Kaggle/runtime execution |
| 2. Simulator inspection | Document model, actuator, sensor, timestep and contact settings | Inspection checklist and metadata schema |
| 3. Dataset generation | Collect synchronized episode-level transitions and optional camera frames | HDF5 writer, validation and collector interfaces |
| 4. EDA and splits | Quality checks, distributions, temporal integrity, ID/OOD splits | EDA script and episode split utilities |
| 5. Probabilistic ensemble | Predict next-state delta and reward with Gaussian NLL | Train/evaluate baseline scripts |

**Important:** Code being present does not mean the simulator has been run or a Go2 dataset/model has been produced. The Go2 simulator and its version-specific task adapter must be run in a compatible Kaggle GPU/runtime. This repository does not contain fabricated Go2 trajectories or a pretrained Go2 locomotion policy.

## Quick start

1. Read [the phase plan](docs/PHASES_1_TO_5.md) and [the integration guide](docs/GO2_MJLAB_INTEGRATION.md).
2. Set up the official simulator using its current upstream instructions. Pin the exact upstream commit and package versions in your experiment record.
3. Copy `configs/dataset.example.yaml` to a private run configuration and fill in the actual task/checkpoint details.
4. Run the adapter smoke test before collecting a pilot.
5. Collect HDF5 shards; validate them; split by complete episode; run EDA.
6. Train the ensemble baseline and evaluate using the exact saved episode split.

Install this project package:

```bash
pip install -e ".[dev,model]"
```

The scripts intentionally do **not** invent a Unitree mjlab Python API. The simulator adapter is an explicit integration boundary because upstream APIs can change. See the integration guide before connecting it.

## Dataset contract

Each transition is action-conditioned and episode-aware:

```text
(obs_t, action_t, reward_t, obs_next, terminated, truncated)
```

Store model-input observations separately from simulator ground-truth state. Store high-level velocity commands and low-level actuator actions separately. Optional RGB/depth frames require explicit camera configuration and timestamp alignment; proprioception-only data must not be described as multimodal visual data.

Splits are by **whole episode**, never by randomly splitting adjacent timesteps. OOD conditions are held out by predefined domain-parameter ranges.

## Baseline scope and limitations

Phase 5 is a probabilistic ensemble baseline for numeric state-delta and reward prediction. Ensemble disagreement is an epistemic-uncertainty proxy, **not** a calibrated decision-risk score. MPC counterfactual regret labels, the decision-risk recognizer, JEPA comparison and sim-to-real validation are later research stages.

Physical Go2 validation requires hardware or a suitable real-robot dataset. Simulation logs alone cannot establish sim-to-real transfer or physical deployment.

## Repository layout

- `src/go2_wm/`: reusable data, validation, split and baseline utilities
- `scripts/`: CLI entry points
- `configs/`: example experiment configuration
- `docs/`: phase plan and simulator integration checklist
- `tests/`: small synthetic unit tests (not Go2 performance tests)

## Reproducibility

Record simulator commit, package versions, task ID, controller checkpoint hash, control/simulation frequency, seeds, domain-randomization ranges, camera settings, and dataset manifest. Never mix pilot/calibration episodes into the final test split.
