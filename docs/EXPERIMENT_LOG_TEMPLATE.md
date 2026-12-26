# Experiment log

Copy this file for every run and fill every field. Do not report an experiment as complete until the artifacts exist.

## Identity
- Run ID:
- Date/time (UTC):
- Purpose (smoke test / pilot / dataset / training / evaluation):
- Git commit of this repository:

## Simulator and robot
- Upstream repository and exact commit:
- Task ID:
- Python / MuJoCo / mjlab / Warp versions:
- GPU model, VRAM, driver and CUDA:
- Simulator timestep:
- Control frequency / decimation:
- Number of parallel environments:
- Robot model/config hash:

## Controller and observations
- Policy/checkpoint source:
- Checkpoint SHA-256:
- Policy input and action dimensions:
- Observation field ordering and normalization:
- High-level command ranges (source evidence):
- Low-level action meaning/units:
- Auto-reset and terminal-observation handling:
- Camera configuration and timestamp rate (if used):

## Dataset
- Output path and shard names:
- Number of episodes / transitions:
- Episode ID ranges:
- Seeds:
- Domain-randomization parameters and ranges:
- Predefined OOD conditions:
- Train/validation/test-ID/test-OOD episode IDs or manifest:
- Validation report:
- EDA report:

## Model
- Model code commit:
- Input/target dimensions:
- Ensemble members / hidden dimension:
- Epochs / batch size / optimizer:
- Normalization source (must be train split only):
- Checkpoint path:
- Evaluation split:
- State-delta RMSE:
- Reward RMSE:
- Predictive interval coverage/calibration:
- Ensemble disagreement summary:

## Limitations and observations
- Failures or unexpected behavior:
- Unvalidated assumptions:
- Reproduction instructions:
