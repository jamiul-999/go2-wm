import json
import pytest

from go2_wm.merge_jsonl import merge_labeled_jsonl


def _row(decision_id, episode_id, model="ensemble"):
    return {
        "decision_id": decision_id,
        "episode_id": episode_id,
        "model_type": model,
        "candidate_sequences": [[[0.0, 0.0, 0.0]], [[0.1, 0.0, 0.0]]],
        "candidate_scores": [0.1, 0.2],
        "oracle": {"candidate_costs": [0.3, 0.1]},
    }


def test_merge_labeled_jsonl_combines_splits_and_preserves_real_lines(tmp_path):
    a = tmp_path / "train.jsonl"
    b = tmp_path / "validation.jsonl"
    out = tmp_path / "all.jsonl"
    a.write_text(json.dumps(_row("d1", "e1")) + "\n")
    b.write_text(json.dumps(_row("d2", "e2")) + "\n")
    report = merge_labeled_jsonl([a, b], out, expected_model="ensemble", min_rows=2)
    lines = out.read_text().splitlines()
    assert len(lines) == 2
    assert report["rows"] == 2
    assert report["model_type"] == "ensemble"


def test_merge_labeled_jsonl_rejects_duplicate_decision_ids(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    a.write_text(json.dumps(_row("duplicate", "e1")) + "\n")
    b.write_text(json.dumps(_row("duplicate", "e2")) + "\n")
    with pytest.raises(ValueError, match="Duplicate decision_id"):
        merge_labeled_jsonl([a, b], tmp_path / "out.jsonl")


def test_merge_labeled_jsonl_rejects_model_mixing_and_missing_oracle(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    a.write_text(json.dumps(_row("d1", "e1", "mlp")) + "\n")
    b.write_text(json.dumps(_row("d2", "e2", "ensemble")) + "\n")
    with pytest.raises(ValueError, match="multiple model types"):
        merge_labeled_jsonl([a, b], tmp_path / "out.jsonl")
    b.write_text(json.dumps({**_row("d3", "e3"), "oracle": {}}) + "\n")
    with pytest.raises(ValueError, match="not oracle-labeled"):
        merge_labeled_jsonl([b], tmp_path / "other.jsonl")
