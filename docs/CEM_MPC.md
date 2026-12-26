# Closed-loop CEM-MPC

`go2_wm.cem` provides a bounded Cross-Entropy Method sequence optimizer and a generic receding-horizon execution harness.

## Control loop

1. Sample bounded high-level command sequences from a Gaussian population.
2. Roll the candidate population through the learned dynamics model in batches (one batched forward pass per horizon step) and score cumulative predicted reward (negative reward is the minimized cost).
3. Select elites and update the sequence mean and standard deviation.
4. Repeat for the configured CEM iterations.
5. Execute only the first high-level command through the adapter.
6. Observe the actual next state and replan, warm-starting from the shifted previous sequence.

This is sequential MPC, unlike the offline open-loop candidate scoring in `planning.py`.

## Python API

```python
from go2_wm.cem import run_closed_loop_cem
from go2_wm.planning import WorldModelPredictor

predictor = WorldModelPredictor("ensemble", "checkpoints/ensemble.pt")
result = run_closed_loop_cem(
    predictor, pinned_mjlab_adapter, max_steps=500,
    horizon=12, population_size=256, elite_count=32,
    iterations=5, seed=2026,
)
```

The adapter implements `Go2Adapter`: `reset(seed=...)` returns an `obs`; `step(command)` returns `next_obs`, scalar `reward`, `terminated` and optional `truncated`. The command is the 3-D high-level velocity command, not the 12-D PPO actuator action. The adapter owns the pinned Mjlab API and verified PPO controller.

## Fair comparison and validation boundary

Use identical seeds, initial states, command bounds, horizon, replanning frequency, population, elite count and iteration count for model variants. Report episode return/cost, falls/termination, constraints, wall-clock planning time, inference time and commands/second. Do not compare offline finite-set regret with closed-loop episode return.

The optimizer and loop can be unit-tested with a fake adapter. Pinned-Mjlab integration, GPU throughput and physical safety remain unverified until actually run; this API does not establish sim-to-real validity.
