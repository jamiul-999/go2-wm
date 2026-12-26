#!/usr/bin/env python3
"""Fail-closed Go2 simulator oracle for candidate body-frame twist sequences.

Run inside the exact pinned unitree_rl_mjlab checkout used for the source rollouts.
The adapter deliberately refuses replay when provenance or source-state alignment fails.
"""
from __future__ import annotations
import os,random,subprocess,hashlib
from dataclasses import asdict, is_dataclass
from pathlib import Path
import numpy as np
import torch
from tensordict import TensorDict

def _model_state(obs):
    actor=obs["actor"]
    if isinstance(actor,torch.Tensor): a=actor.detach().cpu().numpy()[0]
    else:a=np.asarray(actor)[0]
    return np.concatenate((a[:6],a[9:])).astype(np.float32)

def _make(context):
    import mjlab.tasks
    import src.tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner,RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg,load_rl_cfg,load_runner_cls
    from mjlab.utils.torch import configure_torch_backends
    root=Path.cwd()
    if not (root/"scripts"/"play.py").exists():raise RuntimeError("Run from pinned unitree_rl_mjlab root")
    want=context.get("simulator_git_commit")
    got=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if want and got!=want:raise RuntimeError(f"Simulator revision mismatch: {got} != {want}")
    ckpt=Path(os.environ.get("GO2_POLICY_CHECKPOINT",context.get("controller_checkpoint",""))).expanduser()
    if not ckpt.is_file():raise FileNotFoundError(f"Go2 PPO checkpoint not found: {ckpt}")
    expected=context.get("checkpoint_sha256")
    if expected:
        actual=hashlib.sha256(ckpt.read_bytes()).hexdigest()
        if actual!=expected:raise RuntimeError(f"Controller checkpoint hash mismatch: {actual} != {expected}")
    seed=int(context["seed"])
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    configure_torch_backends(); device="cuda:0" if torch.cuda.is_available() else "cpu"
    task=context.get("task") or "Unitree-GO2-Flat"; cfg=load_env_cfg(task,play=True)
    domain=context.get("domain_randomization_overrides") or {}
    if "foot_friction_ranges" in domain:cfg.events["foot_friction"].params["ranges"]=tuple(domain["foot_friction_ranges"])
    if "encoder_bias_range" in domain:cfg.events["encoder_bias"].params["bias_range"]=tuple(domain["encoder_bias_range"])
    if "base_com_ranges" in domain:cfg.events["base_com"].params["ranges"]={int(k):tuple(v) for k,v in domain["base_com_ranges"].items()}
    cfg.scene.num_envs=1;cfg.auto_reset=False
    rl_cfg=load_rl_cfg(task);env=ManagerBasedRlEnv(cfg=cfg,device=device)
    wrapped=RslRlVecEnvWrapper(env,clip_actions=rl_cfg.clip_actions)
    obs,_=env.reset(seed=seed)
    runner_cls=load_runner_cls(task) or MjlabOnPolicyRunner
    runner_cfg=asdict(rl_cfg) if is_dataclass(rl_cfg) else (vars(rl_cfg) if hasattr(rl_cfg,"__dict__") else rl_cfg)
    runner=runner_cls(wrapped,runner_cfg,device=device)
    runner.load(str(ckpt.resolve()),load_cfg={"actor":True},strict=True,map_location=device)
    policy=runner.get_inference_policy(device=device)
    term=env.command_manager.get_term("twist")
    return env,policy,term,rl_cfg,device,obs

def _set_command(term,command):
    cmd=torch.as_tensor(command,dtype=term.vel_command_b.dtype,device=term.vel_command_b.device)
    term.vel_command_b[0]=cmd
    term.is_heading_env[0]=False;term.is_world_env[0]=False;term.is_standing_env[0]=False
    term.vel_command_w[0]=cmd
    term.time_left[0]=1.0e9

def _step(env,policy,term,rl_cfg,obs,command,freeze):
    _set_command(term,command)
    td=TensorDict(obs,batch_size=[1])
    actor=td["actor"]; cmd=torch.as_tensor(command,dtype=actor.dtype,device=actor.device)
    actor[0,6:9]=cmd
    phase=(env.episode_length_buf[0].float()*env.step_dt)%0.6/0.6
    actor[0,9]=torch.sin(2*torch.pi*phase);actor[0,10]=torch.cos(2*torch.pi*phase)
    # Inference mode is restricted to the policy forward pass. MuJoCo/Mjlab
    # stepping may update tensors that must remain ordinary mutable tensors.
    with torch.inference_mode():
        action=policy(td)
        if rl_cfg.clip_actions is not None:
            clip=float(rl_cfg.clip_actions);action=torch.clamp(action,-clip,clip)
        action=action.clone()
    nxt,reward,terminated,truncated,_=env.step(action)
    return nxt,float(reward[0].detach().cpu()),bool(terminated[0].detach().cpu()),bool(truncated[0].detach().cpu())

def _one_replay(context,prefix,target,scale,candidates):
    env,policy,term,rl_cfg,device,obs=_make(context)
    try:
        # Prefix commands reconstruct the exact recorded decision state from reset.
        for i,cmd in enumerate(np.asarray(prefix,dtype=np.float32).reshape(-1,3)):
            obs,_,done,trunc=_step(env,policy,term,rl_cfg,obs,cmd,False)
            if done or trunc:raise RuntimeError(f"Source replay terminated at prefix step {i}")
        target_arr=np.asarray(target,np.float32)
        denom=np.maximum(np.asarray(scale,np.float32),1e-6)
        current=_model_state(obs)
        source_error=float(np.sqrt(np.mean(((current-target_arr)/denom)**2)))
        replay_errors=[]
        costs=[]
        for candidate_index,sequence in enumerate(np.asarray(candidates,dtype=np.float32)):
            # Every candidate must start from the same reconstructed source state.
            obs,_=env.reset(seed=int(context["seed"]))
            for prefix_index,cmd in enumerate(np.asarray(prefix,dtype=np.float32).reshape(-1,3)):
                obs,_,done,trunc=_step(env,policy,term,rl_cfg,obs,cmd,False)
                if done or trunc:
                    raise RuntimeError(
                        f"Prefix terminated during candidate {candidate_index} replay at step {prefix_index}"
                    )
            replayed_state=_model_state(obs)
            replay_error=float(np.sqrt(np.mean(((replayed_state-target_arr)/denom)**2)))
            replay_errors.append(replay_error)
            total=0.0
            for cmd in sequence:
                obs,reward,done,trunc=_step(env,policy,term,rl_cfg,obs,cmd,True)
                total-=reward
                if done or trunc:break
            costs.append(total)
        all_errors=[source_error,*replay_errors]
        return {"simulator_costs":costs,
                "initial_state_error":float(max(all_errors)),
                "source_replay_state_error":source_error,
                "candidate_replay_state_errors":replay_errors,
                "cost_definition":"negative cumulative simulator reward over the fixed candidate horizon; includes terminal reward"}
    finally:env.close()

def evaluate_decision(context,candidate_action_sequences):
    required=("seed","task","simulator_git_commit","controller_checkpoint","replay_prefix_commands",
              "initial_model_observation","initial_obs_scale")
    missing=[k for k in required if k not in context or context[k] is None]
    if missing:raise ValueError(f"Missing replay context: {missing}")
    return _one_replay(context,context["replay_prefix_commands"],context["initial_model_observation"],
                       context["initial_obs_scale"],candidate_action_sequences)
