"""Dataset EDA for transition, simulator-ground-truth and asynchronous streams."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import h5py
import numpy as np

IMAGE_STREAMS={"rgb","depth"}
TIMESTAMP_STREAMS={"timestamps","sim_timestamps","next_sim_timestamps","frame_timestamps",
                   "imu_timestamps","rgb_timestamps","depth_timestamps","contact_timestamps"}

def _numeric_summary(chunks):
    arrays=[np.asarray(x) for x in chunks if np.asarray(x).size]
    if not arrays:return {"samples":0}
    flat=[]
    for x in arrays:
        if x.dtype.kind not in "biuf": continue
        flat.append(x.astype(np.float64,copy=False).reshape(-1,x.shape[-1] if x.ndim>1 else 1))
    if not flat:return {"samples":int(sum(len(x) for x in arrays)),"numeric":False}
    merged=np.concatenate(flat,axis=0)
    return {"samples":int(sum(len(x) for x in arrays)),
            "shape_per_sample":list(arrays[0].shape[1:]),
            "mean":np.mean(merged,axis=0).tolist(),"std":np.std(merged,axis=0).tolist(),
            "min":np.min(merged,axis=0).tolist(),"max":np.max(merged,axis=0).tolist(),
            "finite":bool(np.isfinite(merged).all())}

def summarize_shard(path):
    episodes=[];lengths=[];returns=[];profiles=Counter();roles=Counter()
    seeds=[];simulator_commits=Counter();checkpoint_hashes=Counter()
    stream_chunks={}
    image_info={}
    with h5py.File(path,"r") as h5:
        if "episodes" not in h5:raise ValueError("HDF5 shard has no /episodes group")
        for eid,group in h5["episodes"].items():
            if eid.startswith("_pending_") or str(group.attrs.get("commit_state","complete"))!="complete":
                continue
            episodes.append(eid)
            n=int(group.attrs.get("num_transitions",len(group["rewards"])))
            lengths.append(n)
            rewards=np.asarray(group["rewards"]).reshape(n,-1)[:,0]
            returns.append(float(rewards.sum()))
            metadata=json.loads(group.attrs.get("metadata_json","{}"))
            spec=metadata.get("collection_spec",{})
            profile=spec.get("profile",metadata.get("randomization_profile","unspecified"))
            role=spec.get("metadata",{}).get("split_role","ood" if str(profile).startswith("ood_") else "id")
            profiles[str(profile)]+=1;roles[str(role)]+=1
            if metadata.get("seed") is not None:seeds.append(int(metadata["seed"]))
            if metadata.get("simulator_git_commit"):simulator_commits[str(metadata["simulator_git_commit"])]+=1
            if metadata.get("checkpoint_sha256"):checkpoint_hashes[str(metadata["checkpoint_sha256"])]+=1
            for key,ds in group.items():
                if key in IMAGE_STREAMS:
                    image_info.setdefault(key,[]).append({
                        "frames":int(ds.shape[0]),"frame_shape":list(ds.shape[1:]),
                        "dtype":str(ds.dtype),"bytes":int(ds.size * ds.dtype.itemsize)})
                    continue
                stream_chunks.setdefault(key,[]).append(np.asarray(ds))
    if not episodes:raise ValueError("No committed episodes found")
    fields={key:_numeric_summary(chunks) for key,chunks in sorted(stream_chunks.items())}
    return {
        "episode_count":len(episodes),"transition_count":int(sum(lengths)),
        "episode_ids":sorted(episodes),
        "episode_length":{"min":int(min(lengths)),"median":float(np.median(lengths)),
                          "max":int(max(lengths))},
        "return":{"mean":float(np.mean(returns)),"std":float(np.std(returns)),
                  "min":float(np.min(returns)),"max":float(np.max(returns))},
        "collection_profiles":dict(profiles),"split_roles":dict(roles),
        "seed_range":{"min":min(seeds),"max":max(seeds)} if seeds else None,
        "simulator_commits":dict(simulator_commits),"controller_checkpoint_hashes":dict(checkpoint_hashes),
        "fields":fields,
        "image_streams":{
            key:{"episodes":len(values),"total_frames":int(sum(x["frames"] for x in values)),
                 "frame_shapes":sorted({tuple(x["frame_shape"]) for x in values}),
                 "total_bytes":int(sum(x["bytes"] for x in values))}
            for key,values in image_info.items()},
        "timestamp_streams":[key for key in sorted(stream_chunks) if key in TIMESTAMP_STREAMS],
        "notes":[
            "Episode-level grouping is preserved; transitions from one episode are never treated as independent split units.",
            "Image streams are summarized by frame count, shape and storage only; image pixels are not concatenated into memory.",
            "Ground-truth physics fields and policy observations are reported separately when present."
        ],
    }

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard",required=True)
    parser.add_argument("--output",default="outputs/eda_summary.json")
    args=parser.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(f"Refusing to overwrite existing EDA report: {output}")
    result=summarize_shard(args.shard)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2))
    print(json.dumps({"episodes":result["episode_count"],"transitions":result["transition_count"],
                      "output":str(output),"profiles":result["collection_profiles"]},indent=2))
if __name__=="__main__":main()
