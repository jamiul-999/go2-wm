"""Structural and numerical validation for episode-oriented HDF5 datasets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .data import OPTIONAL, REQUIRED, validate_episode


def validate_shard(path: str | Path):
    report = {
        "path": str(path), "episodes": 0, "transitions": 0,
        "pending_groups": [], "errors": [],
    }
    with h5py.File(path, "r") as h5:
        if "episodes" not in h5:
            raise ValueError("HDF5 file has no /episodes group")
        for eid, group in h5["episodes"].items():
            if eid.startswith("_pending_") or str(group.attrs.get("commit_state", "complete")) != "complete":
                report["pending_groups"].append(eid)
                report["errors"].append(f"{eid}: incomplete staging group from an interrupted write")
                continue
            record = {key: group[key][...] for key in REQUIRED + OPTIONAL if key in group}
            try:
                n = validate_episode(record)
                report["episodes"] += 1
                report["transitions"] += n
                if int(group.attrs.get("num_transitions", -1)) != n:
                    report["errors"].append(f"{eid}: num_transitions attribute mismatch")
            except Exception as exc:
                report["errors"].append(f"{eid}: {exc}")
    if report["episodes"] == 0:
        report["errors"].append("No committed episodes found")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", required=True)
    args = parser.parse_args()
    result = validate_shard(args.shard)
    print(json.dumps(result, indent=2))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
