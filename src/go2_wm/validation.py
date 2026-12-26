"""Structural and numerical validation for episode-oriented HDF5 datasets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from .data import REQUIRED, OPTIONAL, validate_episode


def validate_shard(path: str | Path):
    report = {"path": str(path), "episodes": 0, "transitions": 0, "errors": []}
    with h5py.File(path, "r") as h5:
        if "episodes" not in h5:
            raise ValueError("HDF5 file has no /episodes group")
        for eid, group in h5["episodes"].items():
            record = {key: group[key][...] for key in REQUIRED + OPTIONAL if key in group}
            try:
                n = validate_episode(record)
                report["episodes"] += 1
                report["transitions"] += n
                if int(group.attrs.get("num_transitions", -1)) != n:
                    report["errors"].append(f"{eid}: num_transitions attribute mismatch")
                for timestamp_key in ("sim_timestamps", "timestamps", "imu_timestamps", "rgb_timestamps", "depth_timestamps", "contact_timestamps", "frame_timestamps"):
                    if timestamp_key in record:
                        ts = np.asarray(record[timestamp_key]).reshape(-1)
                        if len(ts) > 1 and np.any(np.diff(ts) <= 0):
                            report["errors"].append(f"{eid}: {timestamp_key} are not strictly increasing")
                if "frame_timestamps" in record and "rgb" in record and "rgb_timestamps" not in record:
                    if len(record["frame_timestamps"]) != len(record["rgb"]):
                        report["errors"].append(f"{eid}: RGB/frame timestamp count mismatch")
            except Exception as exc:
                report["errors"].append(f"{eid}: {exc}")
    if report["episodes"] == 0:
        report["errors"].append("No episodes found")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", required=True)
    args = p.parse_args()
    result = validate_shard(args.shard)
    print(json.dumps(result, indent=2))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
