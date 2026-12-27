"""Import and representation-only evaluation for real Go2 RGB-D episodes.

The adapter expects losslessly decoded camera frames in per-episode NPZ files.
It intentionally does not create proprioception or commanded actions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .visual_jepa import _aligned_rgbd_indices, _rgb_image, encode_rgbd_frames

SOURCE_DATASET = "nullPointerExcept1on/realworld_go2_task0"
SOURCE_URL = "https://huggingface.co/datasets/nullPointerExcept1on/realworld_go2_task0"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def import_real_rgbd_npz(inputs, output, metadata_path, depth_scale_to_meters=None):
    """Import predecoded LeRobot RGB/depth episode arrays into a new HDF5 shard.

    NPZ keys: rgb, depth, rgb_timestamps, depth_timestamps; optional
    measured_velocity. JSON metadata must identify episode, provenance, license,
    camera and source depth encoding. For the published task0 depth stream,
    source millimeters are converted to meters with the explicit 0.001 scale.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite real RGB-D shard: {output}")
    metadata_path = Path(metadata_path)
    base = json.loads(metadata_path.read_text())
    if not isinstance(base, dict):
        raise TypeError("Metadata JSON must contain an object")
    source = base.get("source_dataset", SOURCE_DATASET)
    license_name = base.get("license", "")
    if not source or not license_name or not base.get("timestamp_convention"):
        raise ValueError("Dataset source, license and timestamp convention must be recorded in metadata")
    inputs = [Path(x) for x in inputs]
    if not inputs:
        raise ValueError("At least one per-episode NPZ input is required")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with h5py.File(output, "x") as h5:
        h5.attrs["schema_version"] = "real_go2_rgbd_representation_v1"
        h5.attrs["dataset_provenance_json"] = _write_json(base)
        episodes = h5.create_group("episodes")
        for npz_path in inputs:
            with np.load(npz_path, allow_pickle=False) as z:
                required = ("rgb", "depth", "rgb_timestamps", "depth_timestamps")
                missing = [k for k in required if k not in z]
                if missing:
                    raise ValueError(f"{npz_path}: missing decoded fields {missing}")
                rgb = _rgb_image(z["rgb"])
                depth = np.asarray(z["depth"])
                if depth.ndim == 4 and depth.shape[-1] == 1:
                    depth = depth[..., 0]
                if depth.ndim != 3 or depth.shape[1:] != rgb.shape[1:3]:
                    raise ValueError(f"{npz_path}: depth must match RGB frame dimensions")
                rt = np.asarray(z["rgb_timestamps"], np.float64).reshape(-1)
                dt = np.asarray(z["depth_timestamps"], np.float64).reshape(-1)
                if len(rt) != len(rgb) or len(dt) != len(depth):
                    raise ValueError(f"{npz_path}: timestamps do not match camera frame counts")
                for name, ts in (("RGB", rt), ("depth", dt)):
                    if len(ts) < 2 or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
                        raise ValueError(f"{npz_path}: {name} timestamps must increase strictly")
                depth_meta = dict(base.get("depth_encoding", {}))
                unit = depth_meta.get("unit")
                scale = depth_scale_to_meters
                if scale is None:
                    if unit == "mm": scale = 0.001
                    elif unit in ("m", "meter", "meters"): scale = 1.0
                    else: raise ValueError("Depth unit must be explicit as m or mm")
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError("depth_scale_to_meters must be finite and positive")
                depth_m = depth.astype(np.float32) * float(scale)
                valid = np.isfinite(depth_m) & (depth_m > 0)
                depth_m = np.where(valid, depth_m, 0.0).astype(np.float32)
                eid = str(base.get("episode_id", npz_path.stem))
                if "episode_ids" in z:
                    eid = str(np.asarray(z["episode_ids"]).reshape(-1)[0])
                if not eid or eid in seen:
                    raise ValueError(f"Duplicate or empty source episode ID: {eid!r}")
                seen.add(eid)
                meta = dict(base)
                meta.update({"episode_id": eid, "source_file": str(npz_path),
                    "source_file_sha256": _sha256(npz_path), "data_domain": "physical_unitree_go2",
                    "license": license_name, "source_dataset": source,
                    "source_url": base.get("source_url", SOURCE_URL),
                    "timestamp_convention": base["timestamp_convention"],
                    "depth_encoding": depth_meta,
                    "depth_decoding": {"output_unit": "meters", "scale_to_meters": float(scale),
                                       "validity": "finite and > 0; invalid values stored as zero plus mask"},
                    "action_semantics": base.get("action_semantics",
                        "No commanded action is available; measured velocity, if present, is not a command."),
                    "proprioception_available": False})
                g = episodes.create_group(eid)
                g.create_dataset("rgb", data=rgb, chunks=(1,*rgb.shape[1:]), compression="gzip")
                g.create_dataset("depth", data=depth_m, chunks=(1,*depth_m.shape[1:]), compression="gzip")
                g.create_dataset("depth_valid", data=valid.astype(np.uint8), chunks=(1,*valid.shape[1:]), compression="gzip")
                g.create_dataset("rgb_timestamps", data=rt)
                g.create_dataset("depth_timestamps", data=dt)
                if "measured_velocity" in z:
                    mv = np.asarray(z["measured_velocity"], np.float32)
                    if mv.ndim != 2 or mv.shape[1] != 3:
                        raise ValueError(f"{npz_path}: measured_velocity must have shape [N,3]")
                    g.create_dataset("measured_velocity", data=mv, compression="gzip")
                    meta["measured_velocity_semantics"] = "measured body velocity; not a commanded action"
                g.attrs["metadata_json"] = _write_json(meta)
                g.attrs["commit_state"] = "complete"
        h5.flush()
    return {"output": str(output), "episode_ids": sorted(seen), "episodes": len(seen),
            "claim_boundary": "Camera-only physical data. No proprioception or commanded action is synthesized."}


def _feature_rows(h5_path, episode_ids, checkpoint, device, max_frames_per_episode):
    features = []
    used = []
    with h5py.File(h5_path, "r") as h5:
        for eid in episode_ids:
            if eid not in h5["episodes"]:
                raise KeyError(f"Missing episode {eid}")
            g = h5["episodes"][eid]
            if "rgb" not in g or "depth" not in g:
                raise ValueError(f"{eid}: RGB-D frames are required")
            rt = np.asarray(g["rgb_timestamps"], np.float64)
            dt = np.asarray(g["depth_timestamps"], np.float64)
            lower = max(float(rt[0]), float(dt[0]))
            upper = min(float(rt[-1]), float(dt[-1]))
            q = np.unique(np.concatenate((rt[(rt >= lower) & (rt <= upper)],
                                          dt[(dt >= lower) & (dt <= upper)])))
            if len(q) == 0:
                raise ValueError(f"{eid}: no overlapping causal RGB-D time range")
            rix=np.searchsorted(rt,q,side="right")-1
            dix=np.searchsorted(dt,q,side="right")-1
            valid_query=(rix>=0)&(dix>=0)&(np.abs(rt[np.maximum(rix,0)]-dt[np.maximum(dix,0)])<=.051)
            q=q[valid_query]
            if len(q)==0: raise ValueError(f"{eid}: no synchronized causal RGB-D sample pair")
            ri, di = _aligned_rgbd_indices(rt, dt, q, eid)
            if len(q) > max_frames_per_episode:
                take = np.linspace(0, len(q)-1, max_frames_per_episode).round().astype(int)
                ri, di = ri[take], di[take]
            rgb = np.asarray(g["rgb"][ri])
            depth = np.asarray(g["depth"][di], np.float32)
            valid = np.asarray(g["depth_valid"][di], np.float32) if "depth_valid" in g else None
            features.append(encode_rgbd_frames(checkpoint, rgb, depth, valid, device=device))
            used.extend([{"episode_id": eid, "rgb_frame_index": int(r), "depth_frame_index": int(d)}
                         for r, d in zip(ri, di)])
    if not features:
        raise ValueError("No RGB-D features were encoded")
    return np.concatenate(features), used


def _mmd_rbf(x, y, seed=2026, max_samples=512):
    rng = np.random.default_rng(seed)
    if len(x) > max_samples: x = x[rng.choice(len(x), max_samples, replace=False)]
    if len(y) > max_samples: y = y[rng.choice(len(y), max_samples, replace=False)]
    both = np.concatenate((x, y), axis=0)
    if len(both) > 512:
        both = both[rng.choice(len(both), 512, replace=False)]
    d2 = np.sum((both[:, None] - both[None, :]) ** 2, axis=-1)
    positive = d2[d2 > 0]
    bandwidth = float(np.sqrt(np.median(positive))) if len(positive) else 1.0
    gamma = 1.0 / max(2.0 * bandwidth * bandwidth, 1e-12)
    kxx=np.exp(-gamma*np.sum((x[:,None]-x[None,:])**2,axis=-1))
    kyy=np.exp(-gamma*np.sum((y[:,None]-y[None,:])**2,axis=-1))
    kxy=np.exp(-gamma*np.sum((x[:,None]-y[None,:])**2,axis=-1))
    return float(kxx.mean()+kyy.mean()-2*kxy.mean())


def _distribution(a, b, seed):
    return {"count_a": len(a), "count_b": len(b),
            "mean_l2": float(np.linalg.norm(a.mean(0)-b.mean(0))),
            "std_l2": float(np.linalg.norm(a.std(0)-b.std(0))),
            "rbf_mmd_squared": _mmd_rbf(a,b,seed)}


def evaluate_real_rgbd(sim_shard, split_file, real_shard, checkpoint, output,
                       device=None, max_frames_per_episode=256, seed=2026):
    """Compare frozen simulation-trained RGB-D representations across domains."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite representation report: {output}")
    manifest=json.loads(Path(split_file).read_text())
    ids=manifest.get("splits",{})
    test_id=ids.get("test_id",[]); test_ood=ids.get("test_ood",[])
    if not test_id:
        raise ValueError("Split manifest must include non-empty test_id")
    sim_id, sim_id_rows = _feature_rows(sim_shard,test_id,checkpoint,device,max_frames_per_episode)
    sim_ood, sim_ood_rows = (_feature_rows(sim_shard,test_ood,checkpoint,device,max_frames_per_episode)
                             if test_ood else (None,[]))
    with h5py.File(real_shard,"r") as h5:
        real_ids=sorted(h5["episodes"].keys())
        provenance=json.loads(h5.attrs.get("dataset_provenance_json","{}"))
        episode_metadata={eid:json.loads(h5["episodes"][eid].attrs.get("metadata_json","{}")) for eid in real_ids}
    real, real_rows=_feature_rows(real_shard,real_ids,checkpoint,device,max_frames_per_episode)
    report={"evaluation_type":"representation_distribution_only",
        "sim_test_id_vs_real":_distribution(sim_id,real,seed),
        "episode_ids":{"sim_test_id":list(test_id),"sim_test_ood":list(test_ood),"real":real_ids},
        "frames":{"sim_test_id":sim_id_rows,"sim_test_ood":sim_ood_rows,"real":real_rows},
        "sim_test_ood_vs_real":_distribution(sim_ood,real,seed+1) if sim_ood is not None else None,
        "dataset_provenance":provenance,"real_episode_metadata":episode_metadata,
        "hashes":{"sim_shard_sha256":_sha256(sim_shard),"split_manifest_sha256":_sha256(split_file),
                  "real_shard_sha256":_sha256(real_shard),"checkpoint_sha256":_sha256(checkpoint)},
        "preprocessing":"RGB uint8/0..255 to [0,1]; metric depth in meters, invalid depth zero plus validity mask; shared RGBDEncoder",
        "limitations":["No real proprioceptive state is synthesized.",
            "The source velocity field is measured body velocity, not a commanded action.",
            "Metrics compare frozen encoder feature distributions, not action-conditioned dynamics or planning.",
            "Distribution distances do not establish sim-to-real task performance."]}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2))
    return report


def import_main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",action="append",required=True,help="Decoded per-episode NPZ; repeat per episode")
    p.add_argument("--metadata",required=True); p.add_argument("--output",required=True)
    p.add_argument("--depth-scale-to-meters",type=float,default=None)
    a=p.parse_args(); print(json.dumps(import_real_rgbd_npz(a.input,a.output,a.metadata,a.depth_scale_to_meters),indent=2))


def evaluate_main():
    p=argparse.ArgumentParser(description="Evaluate RGB-D representation transfer")
    p.add_argument("--sim-shard",required=True); p.add_argument("--split",required=True)
    p.add_argument("--real-shard",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--output",required=True); p.add_argument("--max-frames-per-episode",type=int,default=256)
    a=p.parse_args(); print(json.dumps(evaluate_real_rgbd(a.sim_shard,a.split,a.real_shard,a.checkpoint,
        a.output,max_frames_per_episode=a.max_frames_per_episode),indent=2))


if __name__ == "__main__":
    import_main()
