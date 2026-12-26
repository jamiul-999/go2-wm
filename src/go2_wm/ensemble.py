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


def train(shard, split_file, output, members=5, epochs=50, batch_size=1024,
          hidden_dim=256, learning_rate=1e-3, seed=2026, device=None):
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
    payload = {
        "format_version": 1, "models": models, "histories": histories,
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
    predictive_var = np.mean(np.stack(variances), axis=0) + epistemic
    mean_pred = pred.mean(axis=0)
    error = mean_pred - y
    std = np.sqrt(np.maximum(predictive_var, 1e-12))
    coverage = {}
    for level, z in ((0.50, 0.67449), (0.80, 1.28155), (0.90, 1.64485), (0.95, 1.95996)):
        coverage[f"{int(level * 100)}pct"] = {
            "all_targets": float(np.mean(np.abs(error) <= z * std)),
            "state_delta": float(np.mean(np.abs(error[:, :-1]) <= z * std[:, :-1])),
            "reward": float(np.mean(np.abs(error[:, -1]) <= z * std[:, -1])),
        }
    return {
        "split": split_name, "episodes": len(ids), "transitions": len(y),
        "state_delta_rmse": float(np.sqrt(np.mean(error[:, :-1] ** 2))),
        "reward_rmse": float(np.sqrt(np.mean(error[:, -1] ** 2))),
        "mean_ensemble_disagreement": float(np.mean(epistemic)),
        "mean_predictive_variance": float(np.mean(predictive_var)),
        "empirical_predictive_interval_coverage": coverage,
        "note": "Coverage is a basic calibration diagnostic; disagreement is not calibrated decision risk.",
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
