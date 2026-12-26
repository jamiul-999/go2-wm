"""Compact dataset EDA report for numeric transition fields."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def summarize_shard(path):
    episodes, transitions, returns, lengths = [], [], [], []
    fields = {k: [] for k in ("obs", "actions", "rewards", "next_obs")}
    with h5py.File(path, "r") as h5:
        for eid, group in h5["episodes"].items():
            n = len(group["rewards"])
            episodes.append(eid)
            lengths.append(n)
            rewards = np.asarray(group["rewards"]).reshape(n, -1)[:, 0]
            returns.append(float(rewards.sum()))
            for key in fields:
                fields[key].append(np.asarray(group[key]))
    if not episodes:
        raise ValueError("No episodes found")
    result = {"episode_count": len(episodes), "transition_count": int(sum(lengths)),
              "episode_length": {"min": int(min(lengths)), "median": float(np.median(lengths)),
                                 "max": int(max(lengths))},
              "return": {"mean": float(np.mean(returns)), "std": float(np.std(returns)),
                         "min": float(np.min(returns)), "max": float(np.max(returns))},
              "fields": {}}
    for key, chunks in fields.items():
        x = np.concatenate(chunks, axis=0).astype(np.float64)
        result["fields"][key] = {"shape": list(x.shape), "mean": np.mean(x, axis=0).tolist(),
                                 "std": np.std(x, axis=0).tolist(),
                                 "min": np.min(x, axis=0).tolist(),
                                 "max": np.max(x, axis=0).tolist(),
                                 "finite": bool(np.isfinite(x).all())}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", required=True)
    p.add_argument("--output", default="outputs/eda_summary.json")
    args = p.parse_args()
    report = summarize_shard(args.shard)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"episodes": report["episode_count"], "transitions": report["transition_count"],
                      "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
