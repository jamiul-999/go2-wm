#!/usr/bin/env python3
"""Create a reproducible episode-level train/validation/test-ID/test-OOD split."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import h5py,numpy as np

def make(shard,output,seed=2026,ood_prefix="ood_",train_fraction=.70,validation_fraction=.15):
    with h5py.File(shard,"r") as f: ids=sorted(f["episodes"].keys())
    ood=[x for x in ids if x.startswith(ood_prefix)]
    ind=[x for x in ids if x not in set(ood)]
    if len(ind)<3:raise ValueError("Need at least 3 ID episodes for train/validation/test_id")
    if not ood:raise ValueError(f"No test_ood episodes identified by prefix {ood_prefix!r}")
    rng=np.random.default_rng(seed); ind=np.asarray(ind,dtype=object); rng.shuffle(ind)
    n=len(ind); ntr=max(1,int(n*train_fraction)); nval=max(1,int(n*validation_fraction))
    if ntr+nval>=n:ntr=max(1,n-2);nval=1
    split={"version":1,"seed":seed,"shard":str(shard),
      "policy":"whole-episode split; OOD IDs are predesignated by prefix and never used for fitting",
      "fractions":{"train":train_fraction,"validation":validation_fraction,"test_id":"remaining ID episodes","test_ood":"all prefixed OOD episodes"},
      "ood_prefix":ood_prefix,
      "splits":{"train":ind[:ntr].tolist(),"validation":ind[ntr:ntr+nval].tolist(),
                "test_id":ind[ntr+nval:].tolist(),"test_ood":sorted(ood)}}
    if not split["splits"]["test_id"]:raise ValueError("No ID test episodes; collect more ID episodes")
    flat=[x for v in split["splits"].values() for x in v]
    if len(flat)!=len(set(flat)) or set(flat)!=set(ids):raise ValueError("Split overlap or missing episode IDs")
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(split,indent=2))
    return split
def main():
    p=argparse.ArgumentParser();p.add_argument("--shard",required=True);p.add_argument("--output",default="outputs/splits.json")
    p.add_argument("--seed",type=int,default=2026);p.add_argument("--ood-prefix",default="ood_")
    p.add_argument("--train-fraction",type=float,default=.70);p.add_argument("--validation-fraction",type=float,default=.15)
    a=p.parse_args();s=make(a.shard,a.output,a.seed,a.ood_prefix,a.train_fraction,a.validation_fraction)
    print(json.dumps({k:len(v) for k,v in s["splits"].items()},indent=2))
if __name__=="__main__":main()
