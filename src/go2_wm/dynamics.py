"""Deterministic action-conditioned MLP world-model baseline."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import h5py, numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from .splits import validate_manifest

class DynamicsMLP(nn.Module):
    def __init__(self,input_dim,target_dim,hidden=256):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(input_dim,hidden),nn.SiLU(),nn.Linear(hidden,hidden),
            nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,target_dim))
    def forward(self,x): return self.net(x)

def read_episodes(shard,ids):
    rows=[]
    with h5py.File(shard,"r") as f:
        for eid in ids:
            g=f["episodes"][eid]
            rows.append((eid,np.asarray(g["obs"],np.float32),np.asarray(g["actions"],np.float32),
                np.asarray(g["next_obs"],np.float32),np.asarray(g["rewards"],np.float32).reshape(-1,1)))
    return rows

def _flatten(shard,ids):
    eps=read_episodes(shard,ids)
    if not eps: raise ValueError("No episodes selected")
    x=np.concatenate([np.concatenate((o,a),1) for _,o,a,_,_ in eps])
    y=np.concatenate([np.concatenate((n-o,r),1) for _,o,_,n,r in eps])
    return x,y

def train(shard,split_file,output,epochs=100,batch_size=1024,hidden=256,lr=1e-3,seed=2026,device=None,patience=12):
    output_path=Path(output)
    if output_path.exists(): raise FileExistsError(f"Refusing to overwrite existing dynamics checkpoint: {output_path}")
    if epochs<1 or batch_size<1 or patience<1: raise ValueError("epochs, batch_size and patience must be positive")
    torch.manual_seed(seed); np.random.seed(seed); device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    split=json.loads(Path(split_file).read_text()); validate_manifest(split)
    xt,yt=_flatten(shard,split["splits"]["train"]); xv,yv=_flatten(shard,split["splits"]["validation"])
    xm=xt.mean(0); xs=xt.std(0).clip(1e-6); ym=yt.mean(0); ys=yt.std(0).clip(1e-6)
    tr=TensorDataset(torch.tensor((xt-xm)/xs,dtype=torch.float32),torch.tensor((yt-ym)/ys,dtype=torch.float32))
    loader=DataLoader(tr,batch_size=batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed))
    model=DynamicsMLP(xt.shape[1],yt.shape[1],hidden).to(device); opt=torch.optim.AdamW(model.parameters(),lr=lr)
    vx=torch.tensor((xv-xm)/xs,dtype=torch.float32,device=device); vy=torch.tensor((yv-ym)/ys,dtype=torch.float32,device=device)
    best=float("inf"); best_state=None; stale=0
    for epoch in range(epochs):
        model.train(); losses=[]
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device); loss=nn.functional.mse_loss(model(xb),yb)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),10); opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad(): val=float(nn.functional.mse_loss(model(vx),vy).cpu())
        if val<best:
            best=val; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
        else:
            stale+=1
            if stale>=patience: break
    model.load_state_dict(best_state)
    payload={"format_version":1,"model_type":"deterministic_action_conditioned_mlp",
        "state_dict":model.state_dict(),"input_dim":xt.shape[1],"target_dim":yt.shape[1],
        "obs_dim":xt.shape[1]-3,"action_dim":3,"target_schema":"state_delta_plus_scalar_reward","hidden":hidden,
        "x_mean":xm,"x_std":xs,"y_mean":ym,"y_std":ys,
        "train_episode_ids":split["splits"]["train"],"split_manifest":split,"seed":seed}
    Path(output).parent.mkdir(parents=True,exist_ok=True); torch.save(payload,output)
    return {"checkpoint":str(output),"best_validation_normalized_mse":best,"epochs_run":epoch+1,"device":device}

def evaluate(shard,checkpoint,split_name="test_id",device=None,horizons=(1,5,10,25)):
    p=torch.load(checkpoint,map_location="cpu",weights_only=False); split=p["split_manifest"]; validate_manifest(split)
    eps=read_episodes(shard,split["splits"][split_name]); device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    model=DynamicsMLP(p["input_dim"],p["target_dim"],p["hidden"]).to(device); model.load_state_dict(p["state_dict"]); model.eval()
    xm,xs,ym,ys=[np.asarray(p[k]) for k in ("x_mean","x_std","y_mean","y_std")]
    one=[]; multi={int(h):[] for h in horizons}
    for eid,o,a,n,r in eps:
        x=np.concatenate((o,a),1); y=np.concatenate((n-o,r),1)
        with torch.no_grad():
            xx=torch.tensor((x-xm)/xs,dtype=torch.float32,device=device); pred=model(xx).cpu().numpy()*ys+ym
        one.append(pred-y)
        for h in multi:
            for start in range(max(0,len(o)-h+1)):
                state=o[start].copy()
                for j in range(h):
                    inp=np.concatenate((state,a[start+j]))[None,:]
                    with torch.no_grad():
                        z=model(torch.tensor((inp-xm)/xs,dtype=torch.float32,device=device)).cpu().numpy()[0]*ys+ym
                    state=state+z[:-1]
                multi[h].append(state-n[start+h-1])
    err=np.concatenate(one)
    report={"split":split_name,"episodes":len(eps),"transitions":int(len(err)),
        "one_step_state_delta_rmse":float(np.sqrt(np.mean(err[:,:-1]**2))),
        "one_step_reward_rmse":float(np.sqrt(np.mean(err[:,-1]**2))),
        "multi_step_state_rmse":{str(h):float(np.sqrt(np.mean(np.asarray(v)**2))) if v else None for h,v in multi.items()},
        "note":"Open-loop rollout errors are measured on held-out episodes; they are not decision-risk estimates."}
    return report

def train_main():
    p=argparse.ArgumentParser(); p.add_argument("--shard",required=True); p.add_argument("--split",required=True)
    p.add_argument("--output",default="checkpoints/dynamics.pt"); p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=1024); p.add_argument("--hidden",type=int,default=256)
    p.add_argument("--lr",type=float,default=1e-3); p.add_argument("--seed",type=int,default=2026)
    a=p.parse_args(); print(json.dumps(train(a.shard,a.split,a.output,a.epochs,a.batch_size,a.hidden,a.lr,a.seed),indent=2))
def evaluate_main():
    p=argparse.ArgumentParser(); p.add_argument("--shard",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--split-name",default="test_id"); p.add_argument("--output",default="outputs/dynamics_metrics.json")
    a=p.parse_args(); q=Path(a.output)
    if q.exists(): raise FileExistsError(f"Refusing to overwrite evaluation report: {q}")
    r=evaluate(a.shard,a.checkpoint,a.split_name)
    q.parent.mkdir(parents=True,exist_ok=True); q.write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
