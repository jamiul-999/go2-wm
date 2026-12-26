#!/usr/bin/env python3
"""Import canonical QuadSLAM NPZ proprioception into the Phase 11 HDF5 shard."""
from __future__ import annotations
import argparse
import json
from go2_wm.phase11 import import_real_npz


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--episode-id", required=True)
    p.add_argument("--metadata")
    p.add_argument("--expected-hz", type=float, default=50.0)
    p.add_argument("--max-gap-factor", type=float, default=1.5)
    a = p.parse_args()
    result = import_real_npz(a.npz, a.output, a.episode_id, a.metadata,
                             a.expected_hz, a.max_gap_factor)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
