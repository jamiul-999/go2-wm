"""Deterministic episode-level split manifests, with explicitly held-out OOD episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from .data import list_episodes


def make_split(episode_ids: list[str], fractions=None, seed: int = 2026,
               ood_episode_ids: list[str] | None = None):
    fractions = fractions or {"train": 0.70, "validation": 0.15, "test_id": 0.15}
    required = {"train", "validation", "test_id"}
    if set(fractions) != required:
        raise ValueError("Fractions must define train, validation, and test_id")
    if any(v <= 0 for v in fractions.values()) or not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("Split fractions must be positive and sum to 1")
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError("Episode IDs must be unique")
    ood = set(ood_episode_ids or [])
    unknown_ood = ood - set(episode_ids)
    if unknown_ood:
        raise ValueError(f"OOD IDs not present in shard: {sorted(unknown_ood)}")
    remaining = np.asarray(sorted(set(episode_ids) - ood), dtype=object)
    if len(remaining) < 3:
        raise ValueError("Need at least 3 non-OOD episodes for train/validation/test")
    np.random.default_rng(seed).shuffle(remaining)
    n = len(remaining)
    n_train = max(1, int(round(n * fractions["train"])))
    n_val = max(1, int(round(n * fractions["validation"])))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1
    groups = {
        "train": sorted(remaining[:n_train].tolist()),
        "validation": sorted(remaining[n_train:n_train + n_val].tolist()),
        "test_id": sorted(remaining[n_train + n_val:].tolist()),
    }
    if ood:
        groups["test_ood"] = sorted(ood)
    return {"seed": int(seed), "fractions": fractions, "splits": groups}



def infer_ood_episode_ids(shard_path: str | Path, profile_prefix: str = "ood_") -> list[str]:
    """Infer held-out OOD episodes from recorded collection profile metadata."""
    result = []
    with h5py.File(shard_path, "r") as h5:
        for episode_id, group in h5["episodes"].items():
            if episode_id.startswith("_pending_"):
                continue
            metadata = json.loads(group.attrs.get("metadata_json", "{}"))
            spec = metadata.get("collection_spec", {})
            profile = spec.get("profile", metadata.get("randomization_profile", ""))
            split_role = spec.get("metadata", {}).get("split_role")
            if split_role == "ood" or (profile and str(profile).startswith(profile_prefix)):
                result.append(episode_id)
    return sorted(result)


def validate_manifest(manifest):
    groups = manifest["splits"]
    required = {"train", "validation", "test_id"}
    if not required.issubset(groups):
        raise ValueError(f"Missing required splits: {sorted(required - set(groups))}")
    sets = {k: set(v) for k, v in groups.items()}
    names = list(sets)
    for i, name in enumerate(names):
        if not sets[name]:
            raise ValueError(f"Split {name} is empty")
        for other in names[i + 1:]:
            if sets[name] & sets[other]:
                raise ValueError(f"Episode leakage between {name} and {other}")
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--ood-ids", default="", help="Comma-separated preselected OOD episode IDs")
    p.add_argument("--infer-ood-from-metadata", action="store_true",
                   help="Treat collection profiles marked ood_* as test_ood.")
    args = p.parse_args()
    if args.infer_ood_from_metadata and args.ood_ids.strip():
        p.error("Use either --ood-ids or --infer-ood-from-metadata, not both")
    ood_ids = (infer_ood_episode_ids(args.shard) if args.infer_ood_from_metadata
               else [x.strip() for x in args.ood_ids.split(",") if x.strip()])
    manifest = make_split(list_episodes(args.shard), seed=args.seed, ood_episode_ids=ood_ids)
    validate_manifest(manifest)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite split manifest: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: len(v) for k, v in manifest["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
