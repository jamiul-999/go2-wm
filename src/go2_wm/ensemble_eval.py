"""Autoregressive open-loop evaluation for the Gaussian action-conditioned ensemble."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import h5py,numpy as np,torch
from .ensemble import GaussianDynamicsMLP

def evaluate_multistep(shard,checkpoint,split_file,split_name="test_id",horizons=(1,5,10,25),device=None):
    p=torch.load(checkpoint,map_location="cpu",weights_only=False); split=json.loads(Path(split_file).read_text())
    ids=split["splits"][split_name]; device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    models=[]
    for st in p["models"]:
        m=GaussianDynamicsMLP(p["input_dim"],p["target_dim"],p["hidden_dim"]).to(device); m.load_state_dict(st); m.eval(); models.append(m)
    xm,xs,ym,ys=[np.asarray(p[k]) for k in ("x_mean","x_std","y_mean","y_std")]
    errors={int(h):[] for h in horizons}
    with h5py.File(shard,"r") as f:
        for eid in ids:
            g=f["episodes"][eid]; obs=np.asarray(g["obs"],np.float32); act=np.asarray(g["actions"],np.float32); nxt=np.asarray(g["next_obs"],np.float32)
            for h in errors:
                for start in range(max(0,len(obs)-h+1)):
                    state=np.broadcast_to(obs[start],(len(models),obs.shape[1])).copy()
                    for j in range(h):
                        inputs=np.concatenate((state,np.broadcast_to(act[start+j],(len(models),3))),axis=1)
                        xt=torch.tensor((inputs-xm)/xs,dtype=torch.float32,device=device)
                        delta=[]
                        with torch.no_grad():
                            for k,m in enumerate(models):
                                mean,_=m(xt[k:k+1]); y=mean.cpu().numpy()[0]*ys+ym
                                delta.append(y[:-1])
                        state += np.asarray(delta,dtype=np.float32)
                    errors[h].append(state.mean(0)-nxt[start+h-1])
    metrics={str(h):float(np.sqrt(np.mean(np.asarray(v)**2))) if v else None for h,v in errors.items()}
    return {"split":split_name,"multi_step_rollout_rmse_by_horizon":metrics,
            "scope":"Each candidate rollout is open-loop under the logged high-level commands."}
def main():
    p=argparse.ArgumentParser(); p.add_argument("--shard",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--split",required=True); p.add_argument("--split-name",default="test_id")
    p.add_argument("--output",default="outputs/ensemble_multistep.json")
    a=p.parse_args(); r=evaluate_multistep(a.shard,a.checkpoint,a.split,a.split_name)
    q=Path(a.output); q.parent.mkdir(parents=True,exist_ok=True); q.write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
if __name__=="__main__": main()
