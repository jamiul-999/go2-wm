"""Cross-Entropy Method planning and risk-aware receding-horizon execution."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ACTION_LOW = np.asarray([-0.5, -0.5, -0.5], dtype=np.float32)
DEFAULT_ACTION_HIGH = np.asarray([1.0, 0.5, 0.5], dtype=np.float32)

def _score_population(predictor, obs, candidates, uncertainty_penalty=0.0, initial_hidden=None):
    """Score an action-sequence population with batched model calls."""
    count, horizon, _ = candidates.shape
    obs_dim = int(predictor.obs_dim)
    states = np.broadcast_to(np.asarray(obs, dtype=np.float32), (count, obs_dim)).copy()
    total_return = np.zeros(count, dtype=np.float64)
    total_uncertainty = np.zeros(count, dtype=np.float64)
    hidden = None
    if bool(getattr(predictor, "requires_visual_context", False)):
        if initial_hidden is None:
            raise ValueError("This world model requires an image-derived initial_hidden state")
        h = np.asarray(initial_hidden, dtype=np.float32).reshape(-1)
        hidden = np.broadcast_to(h, (count, len(h))).copy()
    elif initial_hidden is not None:
        raise ValueError("initial_hidden was supplied to a model without visual context")
    for step in range(horizon):
        if hidden is None:
            delta, reward, uncertainty = predictor.predict(states, candidates[:, step, :])
        else:
            delta, reward, uncertainty, hidden = predictor.predict_with_hidden(
                states, candidates[:, step, :], hidden
            )
        delta = np.asarray(delta, dtype=np.float32).reshape(count, obs_dim)
        reward = np.asarray(reward, dtype=np.float64).reshape(count)
        uncertainty = np.asarray(uncertainty, dtype=np.float64).reshape(count)
        if (not np.isfinite(delta).all() or not np.isfinite(reward).all()
                or not np.isfinite(uncertainty).all() or np.any(uncertainty < 0)):
            raise ValueError("predictor returned invalid CEM population predictions")
        states += delta
        total_return += reward
        total_uncertainty += uncertainty
    raw_costs = -total_return
    uncertainty_proxy = total_uncertainty / horizon
    objective_costs = raw_costs + float(uncertainty_penalty) * uncertainty_proxy
    raw_order = np.argsort(raw_costs, kind="stable")
    objective_order = np.argsort(objective_costs, kind="stable")
    raw_margin = float(raw_costs[raw_order[1]] - raw_costs[raw_order[0]])
    objective_margin = float(objective_costs[objective_order[1]] - objective_costs[objective_order[0]])
    info = [
        {"predicted_return": float(total_return[i]),
         "uncertainty_proxy": float(uncertainty_proxy[i])}
        for i in range(count)
    ]
    return objective_order, raw_costs, objective_costs, info, raw_margin, objective_margin

def cem_optimize(
    predictor, obs, horizon=12, population_size=256, elite_count=32,
    iterations=5, seed=2026, action_low=DEFAULT_ACTION_LOW,
    action_high=DEFAULT_ACTION_HIGH, initial_mean=None, initial_std=None,
    min_std=0.02, uncertainty_penalty=0.0, initial_hidden=None,
):
    """Optimize bounded high-level action sequences by predicted cost.

    uncertainty_penalty is zero for standard CEM. A positive value adds a
    multiple of the predictor uncertainty proxy to the optimization objective.
    Raw predicted cost is preserved separately in the returned diagnostics.
    """
    if horizon < 1 or population_size < 2 or iterations < 1:
        raise ValueError("horizon/iterations must be positive and population_size >= 2")
    if not 1 <= elite_count < population_size:
        raise ValueError("elite_count must be in [1, population_size)")
    if not np.isfinite(min_std) or min_std <= 0:
        raise ValueError("min_std must be positive and finite")
    if not np.isfinite(uncertainty_penalty) or uncertainty_penalty < 0:
        raise ValueError("uncertainty_penalty must be finite and non-negative")
    low = np.asarray(action_low, dtype=np.float32)
    high = np.asarray(action_high, dtype=np.float32)
    if (low.ndim != 1 or high.shape != low.shape or not np.isfinite(low).all()
            or not np.isfinite(high).all() or np.any(low >= high)):
        raise ValueError("action bounds must be finite same-shaped vectors with low < high")
    action_dim = len(low)
    if action_dim != int(predictor.action_dim):
        raise ValueError(f"action bounds have {action_dim} dims; model expects {predictor.action_dim}")
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    if obs.shape != (int(predictor.obs_dim),) or not np.isfinite(obs).all():
        raise ValueError(f"obs must be finite with shape ({predictor.obs_dim},)")
    rng = np.random.default_rng(seed)
    midpoint = np.broadcast_to((low + high) / 2.0, (horizon, action_dim)).copy()
    mean = midpoint if initial_mean is None else np.asarray(initial_mean, dtype=np.float32).copy()
    if mean.shape != (horizon, action_dim) or not np.isfinite(mean).all():
        raise ValueError(f"initial_mean must be finite with shape ({horizon}, {action_dim})")
    default_std = np.broadcast_to((high - low) / 2.0, (horizon, action_dim)).copy()
    std = default_std if initial_std is None else np.asarray(initial_std, dtype=np.float32).copy()
    if std.shape != (horizon, action_dim) or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError(f"initial_std must be positive with shape ({horizon}, {action_dim})")

    incumbent = None
    trace = []
    final_candidates = final_scores = final_objective = final_info = None
    final_margin = final_objective_margin = 0.0
    for iteration in range(iterations):
        noise = rng.standard_normal((population_size, horizon, action_dim)).astype(np.float32)
        candidates = np.clip(mean[None, ...] + std[None, ...] * noise, low, high)
        candidates[0] = np.clip(incumbent if incumbent is not None else mean, low, high)
        order, raw_scores, objective_scores, info, margin, objective_margin = _score_population(
            predictor, obs, candidates, uncertainty_penalty=uncertainty_penalty,
            initial_hidden=initial_hidden,
        )
        elite_idx = order[:elite_count]
        elites = candidates[elite_idx]
        mean = elites.mean(axis=0)
        std = np.maximum(elites.std(axis=0), min_std)
        incumbent = candidates[int(order[0])].copy()
        trace.append({
            "iteration": iteration,
            "best_predicted_cost": float(raw_scores[order[0]]),
            "best_objective_cost": float(objective_scores[order[0]]),
            "elite_mean_objective_cost": float(np.mean(objective_scores[elite_idx])),
            "ranking_margin": float(margin),
            "objective_ranking_margin": float(objective_margin),
            "mean_std": float(std.mean()),
        })
        final_candidates, final_scores = candidates.copy(), raw_scores.copy()
        final_objective, final_info = objective_scores.copy(), info
        final_margin, final_objective_margin = margin, objective_margin

    best_index = int(np.argmin(final_objective))
    return {
        "action_sequence": final_candidates[best_index].copy(),
        "predicted_cost": float(final_scores[best_index]),
        "objective_cost": float(final_objective[best_index]),
        "predicted_return": float(final_info[best_index]["predicted_return"]),
        "predicted_uncertainty": float(final_info[best_index]["uncertainty_proxy"]),
        "ranking_margin": float(final_margin),
        "objective_ranking_margin": float(final_objective_margin),
        "final_mean": mean,
        "final_std": std,
        "final_population_sequences": final_candidates,
        "final_population_scores": final_scores,
        "final_population_objective_scores": final_objective,
        "final_population_info": final_info,
        "trace": trace,
        "population_size": population_size,
        "elite_count": elite_count,
        "iterations": iterations,
        "seed": seed,
        "uncertainty_penalty": float(uncertainty_penalty),
    }

def _validate_adapter_transition(obs, transition):
    next_obs = np.asarray(transition["next_obs"], dtype=np.float32)
    if next_obs.shape != obs.shape or not np.isfinite(next_obs).all():
        raise ValueError("adapter returned invalid next_obs")
    reward = float(transition["reward"])
    if not np.isfinite(reward):
        raise ValueError("adapter returned non-finite reward")
    return next_obs, reward


def _initial_visual_context(predictor, sample, query_timestamp, current=None):
    """Return latest causal visual latent, retaining an older valid sample."""
    kind=getattr(predictor,"kind",None)
    if kind not in ("visual_jepa","rgbd_jepa"):
        return None,current
    current_latent=(current[0] if isinstance(current,tuple) else current)
    timestamp=sample.get("camera_timestamp")
    if timestamp is None:
        if current_latent is None: raise ValueError(f"{kind} MPC reset has no camera timestamped frame")
        return current
    timestamp=float(timestamp)
    if timestamp>float(query_timestamp)+1e-9:
        if current_latent is None: raise ValueError("MPC camera frame is later than the planner observation")
        return current
    if kind=="rgbd_jepa":
        if "rgb_frame" not in sample or "depth_frame" not in sample:
            if current_latent is None: raise ValueError("RGB-D JEPA MPC requires both RGB and depth camera capture")
            return current
        return predictor.encode_rgbd(sample["rgb_frame"],sample["depth_frame"],sample.get("depth_valid_frame")),timestamp
    if "depth_frame" not in sample:
        if current_latent is None: raise ValueError("Depth JEPA MPC requires camera capture; enable camera_depth")
        return current
    return predictor.encode_depth(sample["depth_frame"],sample.get("depth_valid_frame")),timestamp

def run_closed_loop_cem(
    predictor, adapter, max_steps, horizon=12, population_size=256,
    elite_count=32, iterations=5, seed=2026,
    action_low=DEFAULT_ACTION_LOW, action_high=DEFAULT_ACTION_HIGH,
):
    """Standard CEM MPC: execute one command, reobserve, and replan."""
    started=time.perf_counter()
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    reset = adapter.reset(seed=seed)
    obs = np.asarray(reset["obs"], dtype=np.float32)
    visual_context=None
    visual_timestamp=None
    if getattr(predictor,"kind",None) in ("visual_jepa","rgbd_jepa"):
        visual_context,visual_timestamp=_initial_visual_context(
            predictor,reset,reset.get("planner_observation_timestamp",reset.get("camera_timestamp",0.0)))
    warm_mean = None
    rows = []
    for step in range(max_steps):
        plan = cem_optimize(
            predictor, obs, horizon=horizon, population_size=population_size,
            elite_count=elite_count, iterations=iterations, seed=seed + step,
            action_low=action_low, action_high=action_high, initial_mean=warm_mean,
            initial_hidden=visual_context,
        )
        command = np.asarray(plan["action_sequence"][0], dtype=np.float32)
        transition = adapter.step(command)
        next_obs, reward = _validate_adapter_transition(obs, transition)
        rows.append({
            "timestep": step, "obs": obs.copy(), "command": command.copy(),
            "reward": reward, "next_obs": next_obs.copy(),
            "terminated": bool(transition.get("terminated", False)),
            "truncated": bool(transition.get("truncated", False)),
            "predicted_cost": plan["predicted_cost"],
            "predicted_uncertainty": plan["predicted_uncertainty"],
            "ranking_margin": plan["ranking_margin"],
            "visual_context_timestamp": visual_timestamp,
            "cem_trace": plan["trace"],
        })
        seq = np.asarray(plan["action_sequence"], dtype=np.float32)
        warm_mean = np.concatenate((seq[1:], seq[-1:]), axis=0)
        obs = next_obs
        if getattr(predictor,"kind",None) in ("visual_jepa","rgbd_jepa"):
            sample={key:transition[key] for key in ("rgb_frame","depth_frame","depth_valid_frame","camera_timestamp") if key in transition}
            qtime=transition.get("next_planner_observation_timestamp",transition.get("planner_observation_timestamp",0.0))
            updated=_initial_visual_context(predictor,sample,qtime,(visual_context,visual_timestamp))
            if isinstance(updated,tuple): visual_context,visual_timestamp=updated
            elif updated is not None: visual_context=updated
        if rows[-1]["terminated"] or rows[-1]["truncated"]:
            break
    return {
        "controller": "standard_cem", "seed": seed, "steps": len(rows),
        "episode_return": float(sum(row["reward"] for row in rows)),
        "interventions": 0, "intervention_rate": 0.0,
        "terminated": bool(rows[-1]["terminated"]) if rows else False,
        "truncated": bool(rows[-1]["truncated"]) if rows else False,
        "wall_clock_seconds": float(time.perf_counter()-started),
        "seconds_per_decision": float((time.perf_counter()-started)/max(len(rows),1)),
        "transitions": rows,
    }

def run_closed_loop_risk_aware_cem(
    predictor, adapter, risk_model: str | Path | dict[str, Any], max_steps,
    horizon=12, population_size=256, elite_count=32, iterations=5,
    seed=2026, action_low=DEFAULT_ACTION_LOW, action_high=DEFAULT_ACTION_HIGH,
    risk_threshold=None, uncertainty_penalty=1.0,
):
    """Risk-gated CEM MPC with an uncertainty-penalized fallback planner.

    The classifier sees only current state and pre-action model diagnostics.
    When predicted high-regret probability crosses the validation-selected
    threshold, CEM is rerun with an uncertainty penalty. This is experimental,
    not a safety guarantee.
    """
    from .risk import predict_risk_probability
    started=time.perf_counter()

    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if not np.isfinite(uncertainty_penalty) or uncertainty_penalty <= 0:
        raise ValueError("uncertainty_penalty must be positive and finite")
    payload = (json.loads(Path(risk_model).read_text(encoding="utf-8"))
               if isinstance(risk_model, (str, Path)) else dict(risk_model))
    expected_source_model = payload.get("source_model_type")
    actual_source_model = getattr(predictor,"kind",None)
    if expected_source_model is not None and actual_source_model != expected_source_model:
        raise ValueError(
            f"Risk model was trained for {expected_source_model!r}, "
            f"but planner uses {actual_source_model!r}"
        )
    threshold = float(payload["probability_threshold"] if risk_threshold is None else risk_threshold)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("risk_threshold must be in [0,1]")
    reset = adapter.reset(seed=seed)
    obs = np.asarray(reset["obs"], dtype=np.float32)
    visual_context=None
    visual_timestamp=None
    if getattr(predictor,"kind",None) in ("visual_jepa","rgbd_jepa"):
        visual_context,visual_timestamp=_initial_visual_context(
            predictor,reset,reset.get("planner_observation_timestamp",reset.get("camera_timestamp",0.0)))
    warm_mean = warm_std = None
    rows = []
    for step in range(max_steps):
        step_seed = seed + step
        baseline = cem_optimize(
            predictor, obs, horizon=horizon, population_size=population_size,
            elite_count=elite_count, iterations=iterations, seed=step_seed,
            action_low=action_low, action_high=action_high,
            initial_mean=warm_mean, initial_std=warm_std,
            initial_hidden=visual_context,
        )
        risk_row = {
            "obs": obs.tolist(),
            "candidate_scores": np.asarray(baseline["final_population_scores"], dtype=float).tolist(),
            "candidate_info": baseline["final_population_info"],
            "predicted_margin": baseline["ranking_margin"],
        }
        probability = predict_risk_probability(risk_row, payload)
        intervened = probability >= threshold
        chosen = baseline
        if intervened:
            chosen = cem_optimize(
                predictor, obs, horizon=horizon, population_size=population_size,
                elite_count=elite_count, iterations=iterations,
                seed=step_seed + 1_000_003, action_low=action_low,
                action_high=action_high, initial_mean=baseline["final_mean"],
                initial_std=baseline["final_std"],
                uncertainty_penalty=uncertainty_penalty,
                initial_hidden=visual_context,
            )
        command = np.asarray(chosen["action_sequence"][0], dtype=np.float32)
        transition = adapter.step(command)
        next_obs, reward = _validate_adapter_transition(obs, transition)
        rows.append({
            "timestep": step, "obs": obs.copy(), "command": command.copy(),
            "reward": reward, "next_obs": next_obs.copy(),
            "terminated": bool(transition.get("terminated", False)),
            "truncated": bool(transition.get("truncated", False)),
            "risk_probability": probability, "risk_threshold": threshold,
            "visual_context_timestamp": visual_timestamp,
            "intervened": bool(intervened),
            "baseline_predicted_cost": baseline["predicted_cost"],
            "chosen_predicted_cost": chosen["predicted_cost"],
            "chosen_objective_cost": chosen["objective_cost"],
            "chosen_predicted_uncertainty": chosen["predicted_uncertainty"],
            "baseline_cem_trace": baseline["trace"],
            "intervention_cem_trace": chosen["trace"] if intervened else None,
        })
        seq = np.asarray(chosen["action_sequence"], dtype=np.float32)
        warm_mean = np.concatenate((seq[1:], seq[-1:]), axis=0)
        warm_std = np.asarray(chosen["final_std"], dtype=np.float32)
        obs = next_obs
        if getattr(predictor,"kind",None) in ("visual_jepa","rgbd_jepa"):
            sample={key:transition[key] for key in ("rgb_frame","depth_frame","depth_valid_frame","camera_timestamp") if key in transition}
            qtime=transition.get("next_planner_observation_timestamp",transition.get("planner_observation_timestamp",0.0))
            updated=_initial_visual_context(predictor,sample,qtime,(visual_context,visual_timestamp))
            if isinstance(updated,tuple): visual_context,visual_timestamp=updated
            elif updated is not None: visual_context=updated
        if rows[-1]["terminated"] or rows[-1]["truncated"]:
            break
    return {
        "controller": "risk_aware_cem", "seed": seed, "steps": len(rows),
        "episode_return": float(sum(row["reward"] for row in rows)),
        "interventions": int(sum(row["intervened"] for row in rows)),
        "intervention_rate": float(np.mean([row["intervened"] for row in rows])) if rows else 0.0,
        "wall_clock_seconds": float(time.perf_counter()-started),
        "seconds_per_decision": float((time.perf_counter()-started)/max(len(rows),1)),
        "terminated": bool(rows[-1]["terminated"]) if rows else False,
        "truncated": bool(rows[-1]["truncated"]) if rows else False,
        "risk_threshold": threshold,
        "uncertainty_penalty": float(uncertainty_penalty),
        "transitions": rows,
    }

