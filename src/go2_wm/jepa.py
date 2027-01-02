"""Action-conditioned numeric JEPA-style world model for Go2 proprioception."""
from __future__ import annotations
import argparse,json,copy
from pathlib import Path
import h5py,numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from .splits import validate_manifest

class Encoder(nn.Module):
    def __init__(self,obs_dim,latent=128):
        super().__init__(); self.net=nn.Sequential(nn.Linear(obs_dim,256),nn.SiLU(),nn.Linear(256,latent))
    def forward(self,x): return self.net(x)
class Predictor(nn.Module):
    def __init__(self,latent,action_dim,hidden=256):
        super().__init__(); self.net=nn.Sequential(nn.Linear(latent+action_dim,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,latent+1))
    def forward(self,z,a): return self.net(torch.cat((z,a),-1))
class Decoder(nn.Module):
    def __init__(self,latent,obs_dim):
        super().__init__(); self.net=nn.Sequential(nn.Linear(2*latent,256),nn.SiLU(),nn.Linear(256,obs_dim))
    def forward(self,z,zn): return self.net(torch.cat((z,zn),-1))

def _load(shard,ids):
    xs=[]; acts=[]; nxt=[]; rew=[]
    with h5py.File(shard,"r") as f:
        for eid in ids:
            g=f["episodes"][eid]; o=np.asarray(g["obs"],np.float32); a=np.asarray(g["actions"],np.float32)
            n=np.asarray(g["next_obs"],np.float32); r=np.asarray(g["rewards"],np.float32).reshape(-1,1)
            if o.shape!=n.shape or len(o)!=len(a) or len(o)!=len(r): raise ValueError(f"Bad episode alignment: {eid}")
            xs.append(o); acts.append(a); nxt.append(n); rew.append(r)
    if not xs: raise ValueError("Empty JEPA split")
    return tuple(np.concatenate(x) for x in (xs,acts,nxt,rew))

def train(shard,split_file,output,epochs=100,batch_size=1024,latent=128,lr=3e-4,seed=2026,device=None,ema=.995,patience=12):
    output_path=Path(output)
    if output_path.exists(): raise FileExistsError(f"Refusing to overwrite existing JEPA checkpoint: {output_path}")
    if epochs<1 or batch_size<1 or latent<1 or patience<1: raise ValueError("epochs, batch_size, latent and patience must be positive")
    torch.manual_seed(seed); np.random.seed(seed); device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    split=json.loads(Path(split_file).read_text()); validate_manifest(split)
    o,a,n,r=_load(shard,split["splits"]["train"]); ov,av,nv,rv=_load(shard,split["splits"]["validation"])
    om=o.mean(0); os=o.std(0).clip(1e-6); am=a.mean(0); ass=a.std(0).clip(1e-6)
    tr=TensorDataset(*[torch.tensor(x,dtype=torch.float32) for x in ((o-om)/os,(a-am)/ass,(n-om)/os,r)])
    loader=DataLoader(tr,batch_size=batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed))
    online=Encoder(o.shape[1],latent).to(device); target=copy.deepcopy(online).to(device).eval()
    pred=Predictor(latent,a.shape[1]).to(device); dec=Decoder(latent,o.shape[1]).to(device)
    opt=torch.optim.AdamW(list(online.parameters())+list(pred.parameters())+list(dec.parameters()),lr=lr)
    v=[torch.tensor(x,dtype=torch.float32,device=device) for x in ((ov-om)/os,(av-am)/ass,(nv-om)/os,rv)]
    best=float("inf"); best_state=None; stale=0
    for epoch in range(epochs):
        online.train(); pred.train(); dec.train()
        for ob,ac,no,re in loader:
            ob,ac,no,re=[x.to(device) for x in (ob,ac,no,re)]
            z=online(ob); zn=target(no).detach(); out=pred(z,ac); zp,rr=out[:,:latent],out[:,latent:]
            delta=dec(z,zp)
            loss=nn.functional.mse_loss(zp,zn)+nn.functional.mse_loss(delta,no-ob)+nn.functional.mse_loss(rr,re)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(list(online.parameters())+list(pred.parameters())+list(dec.parameters()),10); opt.step()
            with torch.no_grad():
                for tp,op in zip(target.parameters(),online.parameters()): tp.mul_(ema).add_(op,alpha=1-ema)
        online.eval(); pred.eval(); dec.eval()
        with torch.no_grad():
            z=online(v[0]); zt=target(v[2]); out=pred(z,v[1]); zp,rr=out[:,:latent],out[:,latent:]
            vl=nn.functional.mse_loss(zp,zt)+nn.functional.mse_loss(dec(z,zp),v[2]-v[0])+nn.functional.mse_loss(rr,v[3])
            score=float(vl.cpu())
        if score<best:
            best=score; stale=0
            best_state={k:x.detach().cpu().clone() for k,x in online.state_dict().items()}
            pred_state={k:x.detach().cpu().clone() for k,x in pred.state_dict().items()}
            dec_state={k:x.detach().cpu().clone() for k,x in dec.state_dict().items()}
        else:
            stale+=1
            if stale>=patience: break
    payload={"format_version":1,"model_type":"numeric_action_conditioned_jepa","obs_dim":o.shape[1],
        "action_dim":a.shape[1],"latent_dim":latent,"obs_mean":om,"obs_std":os,"action_mean":am,"action_std":ass,
        "online_encoder":best_state,"target_encoder":best_state,"predictor":pred_state,"decoder":dec_state,
        "split_manifest":split,"seed":seed,"ema":ema}
    Path(output).parent.mkdir(parents=True,exist_ok=True); torch.save(payload,output)
    return {"checkpoint":str(output),"best_validation_loss":best,"epochs_run":epoch+1,"device":device,
        "note":"Numeric/proprioceptive JEPA-style predictor; no image encoder is trained."}

def evaluate(shard,checkpoint,split_name="test_id",device=None):
    p=torch.load(checkpoint,map_location="cpu",weights_only=False); device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    split=p["split_manifest"]; validate_manifest(split); o,a,n,r=_load(shard,split["splits"][split_name])
    enc=Encoder(p["obs_dim"],p["latent_dim"]).to(device); enc.load_state_dict(p["online_encoder"])
    pr=Predictor(p["latent_dim"],p["action_dim"]).to(device); pr.load_state_dict(p["predictor"])
    de=Decoder(p["latent_dim"],p["obs_dim"]).to(device); de.load_state_dict(p["decoder"])
    om,os,am,ass=[np.asarray(p[k]) for k in ("obs_mean","obs_std","action_mean","action_std")]
    with torch.no_grad():
        ob=torch.tensor((o-om)/os,dtype=torch.float32,device=device); ac=torch.tensor((a-am)/ass,dtype=torch.float32,device=device)
        z=enc(ob); out=pr(z,ac); delta=de(z,out[:,:p["latent_dim"]]).cpu().numpy()*os
        reward=out[:,p["latent_dim"]:].cpu().numpy().reshape(-1)
    er=delta-(n-o)
    return {"split":split_name,"transitions":len(o),"state_delta_rmse":float(np.sqrt(np.mean(er**2))),
        "reward_rmse":float(np.sqrt(np.mean((reward-r.reshape(-1))**2))),
        "note":"One-step held-out metrics for a numeric JEPA-style predictor."}

def train_main():
    p=argparse.ArgumentParser(); p.add_argument("--shard",required=True); p.add_argument("--split",required=True)
    p.add_argument("--output",default="checkpoints/jepa.pt"); p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=1024); p.add_argument("--latent",type=int,default=128); p.add_argument("--seed",type=int,default=2026)
    a=p.parse_args(); print(json.dumps(train(a.shard,a.split,a.output,a.epochs,a.batch_size,a.latent,seed=a.seed),indent=2))
def evaluate_main():
    p=argparse.ArgumentParser(); p.add_argument("--shard",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--split-name",default="test_id"); p.add_argument("--output",default="outputs/jepa_metrics.json")
    a=p.parse_args(); q=Path(a.output)
    if q.exists(): raise FileExistsError(f"Refusing to overwrite evaluation report: {q}")
    r=evaluate(a.shard,a.checkpoint,a.split_name); q.parent.mkdir(parents=True,exist_ok=True)
    q.write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
