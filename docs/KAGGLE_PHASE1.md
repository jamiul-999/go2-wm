# Running Phase 1 on Kaggle

This is the operator guide for `notebooks/01_go2_phase1_kaggle.ipynb`.

## What the notebook does

1. Checks that Kaggle assigned a CUDA GPU.
2. Clones the official Unitree `unitree_rl_mjlab` repository if needed, fast-forwards the project repository if it is already present, and records the exact simulator commit.
3. Installs the official pinned dependencies.
4. Confirms that `Unitree-GO2-Flat` is registered.
5. Trains a Go2 flat-ground velocity-tracking PPO policy (the upstream repository does not provide a verified pretrained checkpoint in this workflow).
6. Loads the trained checkpoint and records a short rollout with observations, low-level actions, high-level commands, raw simulator state, foot contacts and applied joint targets.
7. Attempts offscreen RGB video rendering for visual inspection and packages the artifacts.

This is still a Phase 1 validation rollout, not the final research dataset. The updated recorder captures simulator ground truth and realized startup randomization for inspection, but it records one episode per invocation. Dataset-scale collection, OOD design, episode-level splitting and world-model training remain later phases. See [the rollout schema](ROLLOUT_SCHEMA.md).

## Kaggle setup

1. Sign in at https://www.kaggle.com/.
2. Open https://www.kaggle.com/code and create a notebook, or use **File → Open Notebook** in the notebook editor and select the GitHub source:
   https://github.com/jamiul-999/go2-wm/blob/main/notebooks/01_go2_phase1_kaggle.ipynb
3. In the notebook's **Settings / Session options**:
   - Enable **Internet**.
   - Set **Accelerator** to **GPU**. Prefer **T4 x2** if offered; the notebook uses only GPU 0. Avoid selecting a TPU.
   - Start/restart the session after changing the accelerator.
4. Run the notebook cells in order. Do not start training before the dependency and task checks pass.

Kaggle's available accelerators and weekly quotas can vary. The current Kaggle notebook documentation describes a 12-hour CPU/GPU session limit and 20 GB of saved `/kaggle/working` output, but check the limits displayed in your account/session.

## Training budget

The notebook defaults to reusing `/kaggle/working/go2_phase1_artifacts/go2_policy.pt` when that checkpoint already exists. This avoids repeating the expensive training run when you are only updating or testing the recorder. Set `FORCE_RETRAIN = True` in the training cell only when you deliberately want to train a new controller.

When no saved checkpoint exists (a fresh Kaggle session), the notebook trains with:
- `NUM_ENVS = 256`
- `MAX_ITERATIONS = 10001`

A fresh training run is not a quick installation check. It may take a substantial part of the available session. Keep the session active. The upstream Go2 PPO config saves checkpoints periodically under:

```
unitree_rl_mjlab/logs/rsl_rl/go2_velocity/<run_timestamp>/model_<iteration>.pt
```

If the Kaggle session stops before training finishes, do not treat the last checkpoint as a validated locomotion policy. Keep the notebook output and training log; use the exact run directory/checkpoint and configure a deliberate resume run rather than starting a second unrelated run. Ask for help with the error/log before changing dependency versions or training parameters.

## Expected outputs

The notebook creates:

```
/kaggle/working/go2_phase1_artifacts.zip
/kaggle/working/go2_phase1_artifacts/
  go2_policy.pt
  unitree_rl_mjlab_commit.txt
  training.log
  rollout/
    go2_rollout.npz
    rollout_manifest.json
    go2_rollout.mp4   # only if EGL/offscreen rendering works

See docs/ROLLOUT_SCHEMA.md for every NPZ array, ordering and transition semantics.
```

Download the ZIP from the Kaggle notebook **Output** panel after the run completes. Also use **Save Version → Save & Run All** to preserve the executed notebook and its outputs.

## Phase 1 acceptance checklist

- [ ] Dependency install and `pip check` succeed.
- [ ] The official Go2 flat task appears in the task list.
- [ ] PPO training completes and produces a checkpoint.
- [ ] The checkpoint loads with the task's own runner/config.
- [ ] A 500-step (or terminal-limited) rollout is recorded.
- [ ] Observation/action arrays are finite and dimensions are printed.
- [ ] No auto-reset boundary is silently recorded as a physical transition.
- [ ] The robot's motion is visually inspected, either from MP4 or an equivalent viewer run.

A successful notebook execution is not enough if the robot falls immediately or the policy fails to track commands. Inspect the rollout and share the ZIP or, at minimum, the training log, rollout manifest, shapes and any error output before declaring Phase 1 complete.

## Troubleshooting rules

- **No GPU:** enable GPU in Settings and restart the session.
- **P100 / unsupported GPU architecture:** select a T4 if available. Do not force-install a different Warp build without checking compatibility.
- **Internet/clone failure:** ensure Internet is enabled in Kaggle session settings.
- **Dependency conflict:** capture the complete install output and `pip check`; do not randomly upgrade/downgrade Torch, MuJoCo, Warp or RSL-RL.
- **Out of memory:** stop the run and report the GPU type and traceback. We will adjust the number of parallel environments based on evidence.
- **Rendering fails:** the notebook retries numeric rollout collection without MP4. The numeric rollout remains useful; we can debug EGL separately.
- **Training timeout:** preserve the last checkpoint and log. Do not call the policy validated until a rollout is successfully checked.
