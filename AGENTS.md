# Agent instructions

- Main robot is Unitree Go2; do not switch to a humanoid.
- Do not fabricate simulator APIs, trajectories, controller checkpoints, real-robot measurements or experiment results.
- Treat upstream `unitree_rl_mjlab` as version-sensitive. Inspect the pinned checkout before implementing its adapter.
- Preserve episode boundaries and terminal observations. Never split timesteps from one episode across train/validation/test.
- Keep policy observations separate from simulator ground truth to prevent leakage.
- Log high-level commands and low-level actuator actions separately.
- RGB/depth are optional and must have explicit camera configuration and timestamps.
- Phase 5 ensemble disagreement is not calibrated decision risk.
- Never claim sim-to-real validation without real-robot evidence.
- Prefer small, testable changes; add tests for data integrity and split reproducibility.
