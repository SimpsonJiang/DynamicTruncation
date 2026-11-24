"""Score posterior observation reconstructions on common trajectories, with frozen checkpoints."""
import contextlib
import argparse
import csv
import io
from pathlib import Path

import mujoco
import numpy as np
import torch
from dm_control import suite
from omegaconf import OmegaConf

from collect import OUT, KEYS, SOURCES
from networks import MultiDecoder
from training import write
from weight_function import modules
from weight_scan import state

SHAPES = {"position":(6,), "touch":(2,), "velocity":(7,)}
PREFIX = 128
EXAMPLES = {**SOURCES, "cc_off_low": Path(str(SOURCES["cc_good"]).replace("advpositive_only","advoff"))}


class Kinematics:
    def __init__(self):
        self.env = suite.load("hopper","hop")
        self.model = self.env.physics.model.ptr
        self.data = mujoco.MjData(self.model)
        self.torso = self.model.body("torso").id
        self.foot = self.model.body("foot").id
        self.speed_sensor = self.model.sensor("torso_subtreelinvel").adr.item()

    def set_state(self, pos, vel):
        # Proprio omits global root x; height, subtree velocity and posture are invariant to translation.
        self.data.qpos[0] = 0.0
        self.data.qpos[1:] = pos
        self.data.qvel[:] = vel
        mujoco.mj_forward(self.model, self.data)

    def measure(self, pos, vel):
        result=np.empty((*pos.shape[:-1],2))
        for p,v,out in zip(pos.reshape(-1,6),vel.reshape(-1,7),result.reshape(-1,2)):
            self.set_state(p,v)
            out[0] = self.data.xipos[self.torso,2]-self.data.xipos[self.foot,2]
            out[1] = self.data.sensordata[self.speed_sensor]
        return result


def build(run):
    encoder,rssm,reward=modules(run, SHAPES)
    cfg=OmegaConf.load(run/".hydra/config.yaml")
    cfg.device=cfg.model.device=cfg.model.decoder.mlp.device="cpu"
    with contextlib.redirect_stdout(io.StringIO()):
        decoder=MultiDecoder(cfg.model.decoder,rssm._deter,rssm.flat_stoch,SHAPES)
    decoder.load_state_dict({k[len("decoder."):]:v for k,v in state(run).items() if k.startswith("decoder.")},strict=True)
    return encoder,rssm,reward,decoder.eval()


def decode(model, trajectory, length):
    encoder,rssm,reward,decoder=model
    samples={k:torch.from_numpy(trajectory[k][:length+1]) for k in (*KEYS,"is_first","action")}
    torch.manual_seed(12345)
    stoch,deter=rssm.initial(samples["action"].shape[1])
    states,determ=[],[]
    for i in range(length+1):
        obs={k:v[i] for k,v in samples.items() if k!="action"}
        emb=encoder(obs)
        stoch,deter,_=rssm.obs_step(stoch,deter,samples["action"][i],emb,obs["is_first"])
        if i:
            states.append(stoch)
            determ.append(deter)
    states,determ=torch.stack(states),torch.stack(determ)
    outputs=decoder(states,determ)
    data={}
    for k in KEYS:
        dist=outputs[k]
        truth=samples[k][1:]
        pred=dist.mode()
        loss=-dist.log_prob(truth)
        # Calculate again from decoded raw predictions to catch sign, unit or axis mistakes.
        sym=lambda x: torch.sign(x)*torch.log1p(x.abs())
        se=(sym(pred)-sym(truth)).square()
        ref=torch.where(se<1e-8,0,se).sum(-1)
        torch.testing.assert_close(loss,ref,atol=5e-5,rtol=1e-4)
        data[k]=pred.numpy()
        data[k+"_loss"]=loss.numpy()
    f=rssm.get_feat(states,determ)
    data["reward_head"]=reward(f).mode().squeeze(-1).numpy()
    assert all(np.isfinite(v).all() for v in data.values())
    return data


def standing(h):
    return (h>=.6)&(h<=2)


def summarize(traj,pred,length,keys):
    r=traj["reward"][:length]
    gt_h,gt_v=traj["last_hvr"][:length,:,:2].transpose(2,0,1)
    h,v=pred["hv"].transpose(2,0,1)
    masks={"all":np.ones(r.shape,bool),"zero":r==0,"positive_ge_0.1":r>=.1,"high_ge_1":r>=1,
           "whole_episode_return_ge_100":np.broadcast_to(traj["reward"].sum(0)>=100,r.shape)}
    rows=[]
    for tag,mask in masks.items():
        if not mask.any():
            continue
        row=dict(**keys,length=length,subset=tag,n=int(mask.sum()),episodes=int(mask.any(0).sum()))
        for k in KEYS:
            y=traj[k][1:length+1][mask]
            p=pred[k][:length][mask]
            row[k+"_loss"]=float(pred[k+"_loss"][:length][mask].mean())
            row[k+"_mae"]=float(np.abs(p-y).mean())
        row["total_loss"]=sum(row[k+"_loss"] for k in KEYS)
        gh,gv,ph,pv=gt_h[mask],gt_v[mask],h[:length][mask],v[:length][mask]
        row.update(true_h=gh.mean(),decoded_h=ph.mean(),height_mae=np.abs(ph-gh).mean(),
                   true_stand=standing(gh).mean(),decoded_stand=standing(ph).mean(),
                   true_speed=gv.mean(),decoded_speed=pv.mean(),speed_mae=np.abs(pv-gv).mean(),
                   true_terminal_substep_reward=traj["last_hvr"][:length,:,2][mask].mean(),
                   decoded_substep_proxy=(standing(ph)*np.clip(pv/2,0,1)).mean(),
                   true_decision_reward=r[mask].mean(),reward_head=pred["reward_head"][:length][mask].mean())
        rows.append(row)
    return rows


@torch.inference_mode()
def main(limit=None):
    torch.set_num_threads(1)
    kin=Kinematics()
    trajectories={}
    for src in SOURCES:
        with np.load(OUT/f"trajectory_{src}.npz") as f:
            traj=dict(f)
        actual=kin.measure(traj["position"][1:],traj["velocity"][1:])
        np.testing.assert_allclose(actual,traj["last_hvr"][:,:,:2],atol=3e-5,rtol=1e-5)
        trajectories[src]=traj
    with (OUT/"training_windows.csv").open() as f:
        runs={r["run"]:r for r in csv.DictReader(f)}
    named={str(path):name for name,path in EXAMPLES.items()}
    cohort,detail=[],[]
    destination=OUT/"common_trajectory_reconstruction.csv"
    if destination.exists():
        with destination.open() as f:
            cohort=list(csv.DictReader(f))
    done={r["run"] for r in cohort}
    todo=sorted(set(runs)-done,key=lambda p:(p not in named,runs[p]["group"]!="low",p))
    for i,run in enumerate(todo[:limit]):
        model=None
        for src,traj in trajectories.items():
            if src=="cc_low" and run not in named:
                continue
            length=500 if run in named else PREFIX
            cached=OUT/f"decode_{named[run]}_on_{src}.npz" if run in named else None
            if cached and cached.exists():
                with np.load(cached) as f:
                    pred=dict(f)
            else:
                if model is None:
                    model=build(Path(run))
                pred=decode(model,traj,length)
                pred["hv"]=kin.measure(pred["position"],pred["velocity"])
                if cached:
                    np.savez_compressed(cached,**pred)
            keys=dict(run=run,final_eval=runs[run]["final_eval"],group=runs[run]["group"],source=src)
            if src!="cc_low":
                cohort.extend(summarize(traj,pred,PREFIX,keys))
            if run in named:
                detail.extend(summarize(traj,pred,length,keys))
        if len({r["run"] for r in detail})==len(named):
            write("full_episode_examples.csv",detail)
            detail.clear()
        write(destination.name+".partial",cohort)
        destination.with_name(destination.name+".partial").replace(destination)
        print(f"Scored {len(done)+i+1}/{len(runs)}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int)
    main(parser.parse_args().limit)
