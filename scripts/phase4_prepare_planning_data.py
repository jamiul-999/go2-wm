#!/usr/bin/env python3
"""Build the 44-D state + 3-D twist + reward planning shard from frozen Go2 rollouts.

This is a schema bridge for the decision-planning experiment. It does not collect
new simulator data, retrain PPO, or overwrite the Phase 4 dataset/checkpoints.
The default seed map matches the currently collected 8 ID + 2 OOD pilot episodes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from go2_wm.conversion import convert_one
from go2_wm.splits import validate_manifest

SEED_SPLITS = {
    **{seed: "train" for seed in range(4000, 4006)},
    4006: "validation",
    4007: "test_id",
    9000: "test_ood",
    9001: "test_ood",
}


def discover_rollouts(roots: list[Path]) -> dict[int, Path]:
    found: dict[int, Path] = {}
    files: set[Path] = set()
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Rollout root does not exist: {root}")
        if root.is_file():
            candidates = [root] if root.name == "go2_rollout.npz" else []
        else:
            candidates = list(root.rglob("go2_rollout.npz"))
        files.update(p.resolve() for p in candidates)

    for rollout in sorted(files):
        manifest_path = rollout.parent / "rollout_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing rollout provenance file: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        if "seed" not in manifest:
            raise ValueError(f"Manifest has no seed: {manifest_path}")
        seed = int(manifest["seed"])
        if seed not in SEED_SPLITS:
            continue
        if seed in found:
            raise ValueError(
                f"Found multiple rollout files for seed {seed}: {found[seed]} and {rollout}. "
                "Pass only the canonical Phase 3 rollout roots; duplicate seeds are not merged."
            )
        found[seed] = rollout

    missing = sorted(set(SEED_SPLITS) - set(found))
    if missing:
        raise FileNotFoundError(
            f"Missing expected rollout seeds: {missing}. "
            "Check the attached Phase 3 output folders and --rollout-root arguments."
        )
    return found


def build(roots: list[Path], shard_path: Path, split_path: Path) -> dict:
    if shard_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing planning shard: {shard_path}. "
            "Choose a new output path; the completed Phase 4 artifacts are preserved."
        )
    if split_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing split manifest: {split_path}. "
            "Choose a new output path so the previous split cannot be changed silently."
        )

    rollouts = discover_rollouts(roots)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_shard = shard_path.with_name(shard_path.name + ".building")
    tmp_split = split_path.with_name(split_path.name + ".building")

    try:
        episode_rows = []
        for seed in sorted(rollouts):
            episode_id = f"go2_seed_{seed}"
            result = convert_one(rollouts[seed], tmp_shard, episode_id=episode_id)
            if result["obs_dim"] != 44 or result["action_dim"] != 3:
                raise ValueError(
                    f"{episode_id}: converter produced obs/action dims "
                    f"{result['obs_dim']}/{result['action_dim']}; expected 44/3."
                )
            episode_rows.append({
                "episode_id": episode_id,
                "seed": seed,
                "split": SEED_SPLITS[seed],
                "source_npz": str(rollouts[seed]),
                "transitions": int(result["transitions"]),
            })

        splits = {
            "train": [f"go2_seed_{s}" for s in sorted(SEED_SPLITS) if SEED_SPLITS[s] == "train"],
            "validation": [f"go2_seed_{s}" for s in sorted(SEED_SPLITS) if SEED_SPLITS[s] == "validation"],
            "test_id": [f"go2_seed_{s}" for s in sorted(SEED_SPLITS) if SEED_SPLITS[s] == "test_id"],
            "test_ood": [f"go2_seed_{s}" for s in sorted(SEED_SPLITS) if SEED_SPLITS[s] == "test_ood"],
        }
        manifest = {
            "seed": 2026,
            "assignment": "frozen project split by the original rollout seeds; no episode is reassigned",
            "splits": splits,
            "episode_metadata": episode_rows,
            "contract": {
                "observation": "44-D actor proprioception: actor_obs[0:6] concatenated with actor_obs[9:end]",
                "action": "3-D body-frame twist [vx, vy, yaw_rate]",
                "prediction_target": "44-D next-state delta plus scalar simulator reward",
            },
        }
        validate_manifest(manifest)
        tmp_split.write_text(json.dumps(manifest, indent=2))
        tmp_shard.replace(shard_path)
        tmp_split.replace(split_path)
    except Exception:
        if tmp_shard.exists():
            tmp_shard.unlink()
        if tmp_split.exists():
            tmp_split.unlink()
        raise

    return {
        "shard": str(shard_path),
        "split": str(split_path),
        "episodes": len(episode_rows),
        "transitions": sum(row["transitions"] for row in episode_rows),
        "split_sizes": {name: len(ids) for name, ids in splits.items()},
        "episode_rows": episode_rows,
        "contract": manifest["contract"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rollout-root", action="append", required=True,
        help="Directory to search recursively for go2_rollout.npz; repeat for multiple roots.",
    )
    parser.add_argument("--shard", required=True, help="New HDF5 planning shard path.")
    parser.add_argument("--split", required=True, help="New frozen split JSON path.")
    args = parser.parse_args()
    result = build(
        [Path(p).expanduser() for p in args.rollout_root],
        Path(args.shard).expanduser(),
        Path(args.split).expanduser(),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
