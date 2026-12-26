"""Deterministic episode-level split manifests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from .data import list_episodes


def make_split(episode_ids: list[str], fractions=None, seed: int = 2026):
    fractions = fractions or {"train": 0.70, "validation": 0.15, "test_id": 0.15}
    if len(episode_ids) < 3:
        raise ValueError("Need at least 3 complete episodes for train/validation/test")
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError("Episode IDs must be unique")
    if set(fractions) != {"train", "validation", "test_id"}:
        raise ValueError("Fractions must define train, validation, and test_id")
    if any(v <= 0 for v in fractions.values()) or not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("Split fractions must be positive and sum to 1")
    ids = np.asarray(sorted(episode_ids), dtype=object)
    np.random.default_rng(seed).shuffle(ids)
    n = len(ids)
    n_train = max(1, int(round(n * fractions["train"])))
    n_val = max(1, int(round(n * fractions["validation"])))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1
    groups = {
        "train": sorted(ids[:n_train].tolist()),
        "validation": sorted(ids[n_train:n_train + n_val].tolist()),
        "test_id": sorted(ids[n_train + n_val:].tolist()),
    }
    return {"seed": int(seed), "fractions": fractions, "splits": groups}


def validate_manifest(manifest):
    groups = manifest["splits"]
    sets = {k: set(v) for k, v in groups.items()}
    if sets["train"] & sets["validation"] or sets["train"] & sets["test_id"] or sets["validation"] & sets["test_id"]:
        raise ValueError("Episode leakage: split IDs overlap")
    if not all(sets.values()):
        raise ValueError("Every split must contain at least one episode")
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    manifest = make_split(list_episodes(args.shard), seed=args.seed)
    validate_manifest(manifest)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: len(v) for k, v in manifest["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
