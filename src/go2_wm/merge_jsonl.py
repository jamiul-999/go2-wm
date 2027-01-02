"""Merge oracle-labeled JSONL shards without duplicates or model mixing."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def merge_labeled_jsonl(inputs, output, expected_model=None, min_rows=1):
    paths = [Path(item) for item in inputs]
    if not paths:
        raise ValueError("At least one --input JSONL file is required")
    if min_rows < 1:
        raise ValueError("min_rows must be positive")
    out = Path(output)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite merged JSONL: {out}")

    rows = []
    seen = set()
    models = Counter()
    source_counts = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        count = 0
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
                decision_id = row.get("decision_id")
                episode_id = row.get("episode_id")
                model_type = row.get("model_type")
                oracle = row.get("oracle")
                if not decision_id or not episode_id:
                    raise ValueError(f"{path}:{line_number}: missing decision_id or episode_id")
                if decision_id in seen:
                    raise ValueError(f"Duplicate decision_id across inputs: {decision_id}")
                if not isinstance(model_type, str) or not model_type:
                    raise ValueError(f"{path}:{line_number}: missing model_type")
                if expected_model is not None and model_type != expected_model:
                    raise ValueError(
                        f"{path}:{line_number}: model_type={model_type!r}, expected {expected_model!r}"
                    )
                if not isinstance(oracle, dict) or "candidate_costs" not in oracle:
                    raise ValueError(f"{path}:{line_number}: row is not oracle-labeled")
                costs = oracle["candidate_costs"]
                sequences = row.get("candidate_sequences")
                scores = row.get("candidate_scores")
                if not isinstance(costs, list) or not isinstance(sequences, list) or not isinstance(scores, list):
                    raise ValueError(f"{path}:{line_number}: missing candidate arrays")
                if len(costs) < 2 or len(costs) != len(sequences) or len(costs) != len(scores):
                    raise ValueError(f"{path}:{line_number}: candidate arrays have inconsistent lengths")
                if any(not isinstance(value, (int, float)) for value in costs + scores):
                    raise ValueError(f"{path}:{line_number}: candidate costs/scores must be numeric")
                seen.add(decision_id)
                models[model_type] += 1
                rows.append(row)
                count += 1
        if count == 0:
            raise ValueError(f"Input contains no labeled rows: {path}")
        source_counts[str(path)] = count

    if len(rows) < min_rows:
        raise ValueError(f"Merged rows={len(rows)} is below min_rows={min_rows}")
    if len(models) != 1:
        raise ValueError(
            "Risk training expects model-specific decisions. Inputs contain multiple "
            f"model types: {dict(models)}"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()

    return {
        "output": str(out.resolve()),
        "rows": len(rows),
        "unique_decisions": len(seen),
        "model_type": next(iter(models)),
        "source_counts": source_counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True,
                        help="Input oracle-labeled JSONL; repeat once per split.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-model", choices=["mlp", "ensemble", "jepa", "visual_jepa"], default=None)
    parser.add_argument("--min-rows", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(
        merge_labeled_jsonl(args.input, args.output, args.expected_model, args.min_rows),
        indent=2,
    ))


if __name__ == "__main__":
    main()
