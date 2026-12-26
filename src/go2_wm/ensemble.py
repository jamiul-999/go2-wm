"""Gaussian MLP ensemble baseline: predict state delta and scalar reward."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .splits import validate_manifest


class GaussianDynamicsMLP(nn.Module):
    def __init__(self, input_dim: int, target_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.head = nn.Linear(hidden_dim, 2 * target_dim)

    def forward(self, x):
        mean, logvar = self.head(self.body(x)).chunk(2, dim=-1)
        return mean, logvar.clamp(-10.0, 5.0)


def _read_rows(shard, ids):
    xs, ys = [], []
    with h5py.File(shard, "r") as h5:
        for eid in ids:
            g = h5["episodes"][eid]
            obs = np.asarray(g["obs"], dtype=np.float32)
            nxt = np.asarray(g["next_obs"], dtype=np.float32)
            act = np.asarray(g["actions"], dtype=np.float32)
            rew = np.asarray(g["rewards"], dtype=np.float32).reshape(len(obs), 1)
            if obs.shape != nxt.shape:
                raise ValueError(f"{eid}: obs and next_obs shapes differ")
            if len(obs) != len(act) or len(obs) != len(rew):
                raise ValueError(f"{eid}: transition arrays are misaligned")
            xs.append(np.concatenate([obs, act], axis=1))
            ys.append(np.concatenate([nxt - obs, rew], axis=1))
    if not xs:
        raise ValueError("Selected split has no transitions")
    return np.concatenate(xs), np.concatenate(ys)



def fit_variance_scale(errors, predictive_variance, coverage_level=0.90):
    """Fit per-target multiplicative variance scales on validation episodes."""
    from statistics import NormalDist
    error = np.asarray(errors, dtype=np.float64)
    variance = np.asarray(predictive_variance, dtype=np.float64)
    if error.ndim != 2 or variance.shape != error.shape or error.shape[0] < 2:
        raise ValueError("errors and predictive_variance must be aligned [N, targets] arrays")
    if (not np.isfinite(error).all() or not np.isfinite(variance).all()
            or np.any(variance <= 0) or not 0.5 < coverage_level < 1.0):
        raise ValueError("Calibration inputs must be finite, variance positive and coverage in (0.5,1)")
    z = NormalDist().inv_cdf((1.0 + coverage_level) / 2.0)
    standardized = np.abs(error) / np.sqrt(np.maximum(variance, 1e-12))
    quantile = np.quantile(standardized, coverage_level, axis=0)
    scale = np.square(quantile / z)
    return np.clip(scale, 1e-4, 1e4).astype(np.float32)


def _interval_coverage(error, variance):
    error = np.asarray(error, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)
    std = np.sqrt(np.maximum(variance, 1e-12))
    result = {}
    for level, z in (
        (0.50, 0.6744897501960817),
        (0.80, 1.2815515655446004),
        (0.90, 1.6448536269514722),
        (0.95, 1.959963984540054),
    ):
        result[f"{int(level * 100)}pct"] = {
            "all_targets": float(np.mean(np.abs(error) <= z * std)),
            "state_delta": float(np.mean(np.abs(error[:, :-1]) <= z * std[:, :-1])),
            "reward": float(np.mean(np.abs(error[:, -1]) <= z * std[:, -1])),
        }
    return result


def train(shard, split_file, output, members=5, epochs=50, batch_size=1024,
          hidden_dim=256, learning_rate=1e-3, seed=2026, device=None):
    output_path = Path(output)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ensemble checkpoint: {output_path}")
    if members < 2 or epochs < 1 or batch_size < 1:
        raise ValueError("members must be >= 2; epochs and batch_size must be positive")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(Path(split_file).read_text())
    validate_manifest(manifest)
    train_ids, val_ids = manifest["splits"]["train"], manifest["splits"]["validation"]
    x_train, y_train = _read_rows(shard, train_ids)
    x_val, y_val = _read_rows(shard, val_ids)
    x_mean, x_std = x_train.mean(0), x_train.std(0).clip(1e-6)
    y_mean, y_std = y_train.mean(0), y_train.std(0).clip(1e-6)
    xtr = torch.tensor((x_train - x_mean) / x_std, dtype=torch.float32)
    ytr = torch.tensor((y_train - y_mean) / y_std, dtype=torch.float32)
    xva = torch.tensor((x_val - x_mean) / x_std, dtype=torch.float32, device=device)
    yva = torch.tensor((y_val - y_mean) / y_std, dtype=torch.float32, device=device)
    models, histories, bootstrap_ids = [], [], []
    for member in range(members):
        # Episode bootstrap preserves within-episode temporal dependence better
        # than independently resampling individual transitions.
        rng = np.random.default_rng(seed + member)
        member_ids = rng.choice(train_ids, size=len(train_ids), replace=True).tolist()
        bootstrap_ids.append(member_ids)
        xm, ym = _read_rows(shard, member_ids)
        member_x = torch.tensor((xm - x_mean) / x_std, dtype=torch.float32)
        member_y = torch.tensor((ym - y_mean) / y_std, dtype=torch.float32)
        gen = torch.Generator().manual_seed(seed + member)
        loader = DataLoader(TensorDataset(member_x, member_y), batch_size=batch_size,
                            shuffle=True, generator=gen)
        model = GaussianDynamicsMLP(xtr.shape[1], ytr.shape[1], hidden_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        best_val, best_state, stale = float("inf"), None, 0
        for epoch in range(epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                mean, logvar = model(xb)
                loss = 0.5 * (logvar + (yb - mean).square() * torch.exp(-logvar)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                mean, logvar = model(xva)
                val_loss = float((0.5 * (logvar + (yva - mean).square() * torch.exp(-logvar))).mean())
            if val_loss < best_val:
                best_val, best_state, stale = val_loss, {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}, 0
            else:
                stale += 1
            if stale >= 8:
                break
        model.load_state_dict(best_state)
        models.append({k: v.cpu() for k,v in model.state_dict().items()})
        histories.append({"member": member, "best_validation_nll": best_val, "epochs_run": epoch + 1})
    # Calibrate predictive variance only on validation episodes. The same fixed
    # per-target scale is reused for held-out tests and decision-time uncertainty.
    val_means, val_aleatoric = [], []
    for state_dict in models:
        member_model = GaussianDynamicsMLP(xtr.shape[1], ytr.shape[1], hidden_dim).to(device)
        member_model.load_state_dict(state_dict)
        member_model.eval()
        with torch.no_grad():
            member_mean, member_logvar = member_model(xva)
        val_means.append(member_mean.detach().cpu().numpy() * y_std + y_mean)
        val_aleatoric.append(np.exp(member_logvar.detach().cpu().numpy()) * np.square(y_std))
    val_mean_stack = np.stack(val_means, axis=0)
    val_aleatoric_stack = np.stack(val_aleatoric, axis=0)
    val_epistemic = val_mean_stack.var(axis=0)
    val_uncalibrated_variance = val_aleatoric_stack.mean(axis=0) + val_epistemic
    val_ensemble_mean = val_mean_stack.mean(axis=0)
    variance_scale = fit_variance_scale(y_val - val_ensemble_mean, val_uncalibrated_variance)
    val_calibrated_variance = val_uncalibrated_variance * variance_scale[None, :]
    payload = {
        "format_version": 1, "models": models, "histories": histories,
        "calibration_variance_scale": variance_scale,
        "calibration_coverage_level": 0.90,
        "validation_uncalibrated_coverage": _interval_coverage(
            y_val - val_ensemble_mean, val_uncalibrated_variance
        ),
        "validation_calibrated_coverage": _interval_coverage(
            y_val - val_ensemble_mean, val_calibrated_variance
        ),
        "input_dim": int(xtr.shape[1]), "target_dim": int(ytr.shape[1]),
        "hidden_dim": hidden_dim, "obs_dim": int(xtr.shape[1] - 3), "action_dim": 3,
        "target_schema": "state_delta_plus_scalar_reward",
        "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std,
        "split_manifest": manifest, "train_episode_ids": train_ids,
        "validation_episode_ids": val_ids, "bootstrap_episode_ids": bootstrap_ids, "seed": seed,
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    return {"device": device, "members": members, "train_transitions": len(x_train),
            "validation_transitions": len(x_val), "histories": histories, "checkpoint": str(output)}


def evaluate(shard, checkpoint, split_name="test_id", device=None):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    manifest = payload["split_manifest"]
    validate_manifest(manifest)
    ids = manifest["splits"][split_name]
    x, y = _read_rows(shard, ids)
    xm, xs = np.asarray(payload["x_mean"]), np.asarray(payload["x_std"])
    ym, ys = np.asarray(payload["y_mean"]), np.asarray(payload["y_std"])
    xt = torch.tensor((x - xm) / xs, dtype=torch.float32)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    xt = xt.to(device)
    preds, variances = [], []
    for state in payload["models"]:
        model = GaussianDynamicsMLP(payload["input_dim"], payload["target_dim"], payload["hidden_dim"]).to(device)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            mean, logvar = model(xt)
        preds.append(mean.cpu().numpy() * ys + ym)
        variances.append(np.exp(logvar.cpu().numpy()) * (ys ** 2))
    pred = np.stack(preds)
    epistemic = pred.var(axis=0)
    uncalibrated_variance = np.mean(np.stack(variances), axis=0) + epistemic
    mean_pred = pred.mean(axis=0)
    error = mean_pred - y
    scale = np.asarray(payload.get("calibration_variance_scale", np.ones(y.shape[1])), dtype=np.float64)
    if scale.shape != (y.shape[1],) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Checkpoint has an invalid per-target calibration variance scale")
    predictive_var = uncalibrated_variance * scale[None, :]
    coverage = _interval_coverage(error, predictive_var)
    uncalibrated_coverage = _interval_coverage(error, uncalibrated_variance)
    return {
        "split": split_name, "episodes": len(ids), "transitions": len(y),
        "state_delta_rmse": float(np.sqrt(np.mean(error[:, :-1] ** 2))),
        "reward_rmse": float(np.sqrt(np.mean(error[:, -1] ** 2))),
        "mean_ensemble_disagreement": float(np.mean(epistemic)),
        "mean_predictive_variance": float(np.mean(predictive_var)),
        "empirical_predictive_interval_coverage": coverage,
        "uncalibrated_predictive_interval_coverage": uncalibrated_coverage,
        "calibration_variance_scale": scale.tolist(),
        "calibration_method": "Per-target 90% absolute standardized-residual quantile fit on validation split only.",
        "note": "Calibration is marginal per target on validation data; it is not a guarantee under OOD shift or decision regret.",
    }


def train_main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", required=True); p.add_argument("--split", required=True)
    p.add_argument("--output", default="checkpoints/ensemble.pt")
    p.add_argument("--members", type=int, default=5); p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=1024); p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--seed", type=int, default=2026); p.add_argument("--device", default=None)
    a = p.parse_args()
    print(json.dumps(train(a.shard, a.split, a.output, a.members, a.epochs,
                           a.batch_size, a.hidden_dim, seed=a.seed, device=a.device), indent=2))


def evaluate_main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", required=True); p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test_id"); p.add_argument("--output", default="outputs/ensemble_metrics.json")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    if Path(a.output).exists():
        raise FileExistsError(f"Refusing to overwrite evaluation report: {a.output}")
    report = evaluate(a.shard, a.checkpoint, a.split, a.device)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
