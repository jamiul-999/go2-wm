"""Cross-Entropy Method planning and generic receding-horizon execution."""
from __future__ import annotations

import numpy as np

DEFAULT_ACTION_LOW = np.asarray([-0.5, -0.5, -0.5], dtype=np.float32)
DEFAULT_ACTION_HIGH = np.asarray([1.0, 0.5, 0.5], dtype=np.float32)


def _score_population(predictor, obs, candidates):
    """Vectorized open-loop population scoring; one batched model call per horizon step."""
    count, horizon, action_dim = candidates.shape
    obs_dim = int(predictor.obs_dim)
    states = np.broadcast_to(np.asarray(obs, dtype=np.float32), (count, obs_dim)).copy()
    total_return = np.zeros(count, dtype=np.float64)
    total_uncertainty = np.zeros(count, dtype=np.float64)
    for step in range(horizon):
        delta, reward, uncertainty = predictor.predict(states, candidates[:, step, :])
        delta = np.asarray(delta, dtype=np.float32).reshape(count, obs_dim)
        reward = np.asarray(reward, dtype=np.float64).reshape(count)
        uncertainty = np.asarray(uncertainty, dtype=np.float64).reshape(count)
        if not np.isfinite(delta).all() or not np.isfinite(reward).all() or not np.isfinite(uncertainty).all():
            raise ValueError("predictor returned non-finite CEM population predictions")
        states += delta
        total_return += reward
        total_uncertainty += uncertainty
    scores = -total_return
    order = np.argsort(scores)
    margin = float(scores[order[1]] - scores[order[0]])
    info = [
        {"predicted_return": float(total_return[i]),
         "uncertainty_proxy": float(total_uncertainty[i] / horizon)}
        for i in range(count)
    ]
    return order, scores, info, margin


def cem_optimize(predictor, obs, horizon=12, population_size=256, elite_count=32,
                 iterations=5, seed=2026, action_low=DEFAULT_ACTION_LOW,
                 action_high=DEFAULT_ACTION_HIGH, initial_mean=None,
                 initial_std=None, min_std=0.02):
    """Optimize bounded high-level action sequences by predicted cumulative cost."""
    if horizon < 1 or population_size < 2 or iterations < 1:
        raise ValueError("horizon/iterations must be positive and population_size >= 2")
    if not 1 <= elite_count < population_size:
        raise ValueError("elite_count must be in [1, population_size)")
    if min_std <= 0:
        raise ValueError("min_std must be positive")
    low = np.asarray(action_low, dtype=np.float32)
    high = np.asarray(action_high, dtype=np.float32)
    if low.ndim != 1 or high.shape != low.shape or np.any(low >= high):
        raise ValueError("action bounds must be same-shaped 1-D vectors with low < high")
    action_dim = len(low)
    if action_dim != int(predictor.action_dim):
        raise ValueError(f"action bounds have {action_dim} dims; model expects {predictor.action_dim}")
    if np.asarray(obs).reshape(-1).shape != (int(predictor.obs_dim),):
        raise ValueError(f"obs must have shape ({predictor.obs_dim},)")
    rng = np.random.default_rng(seed)
    midpoint = np.broadcast_to((low + high) / 2.0, (horizon, action_dim)).copy()
    mean = midpoint if initial_mean is None else np.asarray(initial_mean, dtype=np.float32).copy()
    if mean.shape != (horizon, action_dim):
        raise ValueError(f"initial_mean must have shape ({horizon}, {action_dim})")
    default_std = np.broadcast_to((high - low) / 2.0, (horizon, action_dim)).copy()
    std = default_std if initial_std is None else np.asarray(initial_std, dtype=np.float32).copy()
    if std.shape != (horizon, action_dim) or np.any(std <= 0):
        raise ValueError(f"initial_std must be positive with shape ({horizon}, {action_dim})")
    best = None
    trace = []
    for iteration in range(iterations):
        noise = rng.standard_normal((population_size, horizon, action_dim)).astype(np.float32)
        candidates = np.clip(mean[None, ...] + std[None, ...] * noise, low, high)
        candidates[0] = np.clip(mean, low, high)
        order, scores, info, margin = _score_population(predictor, obs, candidates)
        elite_idx = order[:elite_count]
        elites = candidates[elite_idx]
        mean = elites.mean(axis=0)
        std = np.maximum(elites.std(axis=0), min_std)
        idx = int(order[0])
        if best is None or float(scores[idx]) < best["predicted_cost"]:
            best = {
                "action_sequence": candidates[idx].copy(),
                "predicted_cost": float(scores[idx]),
                "predicted_return": float(info[idx]["predicted_return"]),
                "predicted_uncertainty": float(info[idx]["uncertainty_proxy"]),
            }
        trace.append({
            "iteration": iteration,
            "best_predicted_cost": float(scores[idx]),
            "elite_mean_cost": float(np.mean(scores[elite_idx])),
            "ranking_margin": float(margin),
            "mean_std": float(std.mean()),
        })
    return {
        **best, "final_mean": mean, "final_std": std, "trace": trace,
        "population_size": population_size, "elite_count": elite_count,
        "iterations": iterations, "seed": seed,
    }


def run_closed_loop_cem(predictor, adapter, max_steps, horizon=12,
                        population_size=256, elite_count=32, iterations=5,
                        seed=2026, action_low=DEFAULT_ACTION_LOW,
                        action_high=DEFAULT_ACTION_HIGH):
    """Execute one high-level command, reobserve, and replan until terminal."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    reset = adapter.reset(seed=seed)
    obs = np.asarray(reset["obs"], dtype=np.float32)
    warm_mean = None
    rows = []
    for step in range(max_steps):
        plan = cem_optimize(
            predictor, obs, horizon=horizon, population_size=population_size,
            elite_count=elite_count, iterations=iterations, seed=seed + step,
            action_low=action_low, action_high=action_high,
            initial_mean=warm_mean,
        )
        command = np.asarray(plan["action_sequence"][0], dtype=np.float32)
        transition = adapter.step(command)
        next_obs = np.asarray(transition["next_obs"], dtype=np.float32)
        if next_obs.shape != obs.shape or not np.isfinite(next_obs).all():
            raise ValueError("adapter returned invalid next_obs")
        rows.append({
            "timestep": step, "obs": obs.copy(), "command": command.copy(),
            "reward": float(transition["reward"]), "next_obs": next_obs.copy(),
            "terminated": bool(transition.get("terminated", False)),
            "truncated": bool(transition.get("truncated", False)),
            "predicted_cost": plan["predicted_cost"],
            "predicted_uncertainty": plan["predicted_uncertainty"],
            "cem_trace": plan["trace"],
        })
        seq = np.asarray(plan["action_sequence"], dtype=np.float32)
        warm_mean = np.concatenate((seq[1:], seq[-1:]), axis=0)
        obs = next_obs
        if rows[-1]["terminated"] or rows[-1]["truncated"]:
            break
    return {
        "seed": seed, "steps": len(rows),
        "episode_return": float(sum(row["reward"] for row in rows)),
        "terminated": bool(rows[-1]["terminated"]) if rows else False,
        "truncated": bool(rows[-1]["truncated"]) if rows else False,
        "transitions": rows,
    }
