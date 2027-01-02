import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest


def _module():
    script=Path(__file__).parents[1]/"scripts"/"phase8_run_oracle_jsonl.py"
    sys.path.insert(0,str(script.parent))
    spec=importlib.util.spec_from_file_location("phase8_run_oracle_jsonl",script)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def _decision():
    row={"decision_id":"ep:0","episode_id":"ep","timestep":0,
         "obs":[0.]*44,"candidate_sequences":np.zeros((2,3,3)).tolist(),
         "oracle_context":{"seed":1,"controller_checkpoint":"policy.pt",
                           "checkpoint_sha256":"abc","simulator_git_commit":"pinned",
                           "collection_spec_fingerprint":"spec"}}
    row["decision_fingerprint"]=hashlib.sha256(json.dumps(
        row,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return row


def test_oracle_resume_binds_rows_to_decision_and_recovers_torn_output(tmp_path,monkeypatch):
    module=_module(); source=tmp_path/"decisions.jsonl"; output=tmp_path/"oracle.jsonl"
    source.write_text(json.dumps(_decision())+"\n")
    monkeypatch.setattr(module,"evaluate_decision",lambda *_:{"simulator_costs":[1.,2.],
        "initial_state_error":0.,"cost_definition":"finite candidate simulator replay"})
    result=module.run(source,output)
    assert result["oracle_records"]==1
    with output.open("ab") as stream: stream.write(b'{"decision_id":"torn"')
    assert module.run(source,output)["oracle_records"]==1
    conflict=_decision(); conflict["candidate_sequences"][0][0][0]=.1
    source.write_text(json.dumps(conflict)+"\n")
    with pytest.raises(ValueError,match="fingerprint"):
        module.run(source,output)


def test_oracle_rejects_duplicate_decision_ids(tmp_path):
    module=_module(); row=_decision(); source=tmp_path/"decisions.jsonl"
    source.write_text(json.dumps(row)+"\n"+json.dumps(row)+"\n")
    with pytest.raises(ValueError,match="unique"):
        module.run(source,tmp_path/"oracle.jsonl")
