#!/usr/bin/env python3
"""Phase 4: episode-aware dataset quality checks and compact EDA figures."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import h5py,numpy as np

def run(shard,out_dir):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True); episodes=[]; all_obs=[];all_act=[];all_rew=[]
    with h5py.File(shard,"r") as f:
        for eid,g in f["episodes"].items():
            o=np.asarray(g["obs"]);a=np.asarray(g["actions"]);n=np.asarray(g["next_obs"]);r=np.asarray(g["rewards"]).reshape(-1)
            finite=all(np.isfinite(x).all() for x in (o,a,n,r))
            row={"episode_id":eid,"transitions":len(o),"obs_dim":o.shape[1],"action_dim":a.shape[1],
                 "finite":bool(finite),"reward_mean":float(r.mean()),"reward_std":float(r.std()),
                 "action_mean":a.mean(0).tolist(),"action_std":a.std(0).tolist(),
                 "termination_count":int(np.asarray(g["terminated"]).sum()),
                 "truncation_count":int(np.asarray(g["truncated"]).sum()),
                 "metadata":json.loads(g.attrs.get("metadata_json","{}"))}
            episodes.append(row)
            if not finite:raise ValueError(f"{eid} has NaN/Inf")
            all_obs.append(o);all_act.append(a);all_rew.append(r)
    if not episodes:raise ValueError("No episodes in HDF5 shard")
    O=np.concatenate(all_obs);A=np.concatenate(all_act);R=np.concatenate(all_rew)
    report={"shard":str(shard),"num_episodes":len(episodes),"num_transitions":int(len(O)),
       "observation_dim":int(O.shape[1]),"action_dim":int(A.shape[1]),"episode_records":episodes,
       "checks":{"all_numeric_data_finite":True,"all_episodes_have_same_observation_dim":len({x["obs_dim"] for x in episodes})==1,
                 "all_episodes_have_3d_planner_action":all(x["action_dim"]==3 for x in episodes)},
       "aggregate":{"obs_mean":O.mean(0).tolist(),"obs_std":O.std(0).tolist(),
                    "action_mean":A.mean(0).tolist(),"action_std":A.std(0).tolist(),
                    "reward_mean":float(R.mean()),"reward_std":float(R.std())}}
    (out/"phase4_eda.json").write_text(json.dumps(report,indent=2))
    try:
        import matplotlib.pyplot as plt
        for label,x in (("reward",R),("action_vx",A[:,0]),("action_vy",A[:,1]),("action_yaw_rate",A[:,2])):
            fig,ax=plt.subplots();ax.hist(x,bins=50);ax.set_title(label);ax.set_xlabel(label);ax.set_ylabel("count")
            fig.tight_layout();fig.savefig(out/f"{label}_hist.png",dpi=140);plt.close(fig)
        fig,ax=plt.subplots()
        ax.plot(np.arange(len(R)),R,linewidth=.7);ax.set_xlabel("transition index (episodes concatenated)");ax.set_ylabel("reward");ax.set_title("Reward trace")
        fig.tight_layout();fig.savefig(out/"reward_trace.png",dpi=140);plt.close(fig)
        report["plots_created"]=True
    except ImportError:report["plots_created"]=False
    (out/"phase4_eda.json").write_text(json.dumps(report,indent=2))
    return report
def main():
    p=argparse.ArgumentParser();p.add_argument("--shard",required=True);p.add_argument("--output-dir",default="outputs/phase4")
    a=p.parse_args();r=run(a.shard,a.output_dir);print(json.dumps({"episodes":r["num_episodes"],"transitions":r["num_transitions"],"checks":r["checks"]},indent=2))
if __name__=="__main__":main()
