"""Compatibility CLI for the Phase 11 30-D physical Go2 transfer diagnostic."""
from __future__ import annotations
import argparse
import json
from .phase11 import evaluate_real


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--real-shard",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--output",default="outputs/phase11_real_transfer.json")
    a=p.parse_args()
    print(json.dumps(evaluate_real(a.real_shard,a.checkpoint,a.output),indent=2))


if __name__=="__main__":
    main()
