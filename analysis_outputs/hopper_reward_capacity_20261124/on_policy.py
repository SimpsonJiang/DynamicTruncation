"""Decode each low-scoring model's own real trajectories, using mode and sampled actions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from probe_capacity import OUT,SHAPES,KEYS,modules,state,MLPHead,inputs,summary
from envs import make_env


@torch.no_grad()
def run_one(run):
    cfg=OmegaConf.load(run/".hydra/config.yaml")
    cfg.env.seed=31001
    cfg.device=cfg.env.device=cfg.model.actor.device="cpu"
    cfg.model.actor.shape=[4];cfg.model.actor.dist=cfg.model.actor.dist.cont
    enc,rssm,head=modules(run,SHAPES)
    actor=MLPHead(cfg.model.actor,rssm.feat_size)
    actor.load_state_dict({k[6:]:v for k,v in state(run).items() if k.startswith("actor.")},strict=True)
    actor.eval()
    envs=[make_env(cfg.env,j%4) for j in range(8)]
    for env in envs:env.unwrapped.render=lambda:np.zeros((1,1,3),np.uint8)
    torch.manual_seed(42173)
    stoch,deter=rssm.initial(8)
    actions=torch.zeros(8,4)
    obs=[env.reset() for env in envs]
    truth=[];pred=[];p0=[]
    for t in range(501):
        data={k:torch.as_tensor(np.stack([np.atleast_1d(o[k]) for o in obs])) for k in (*KEYS,"is_first")}
        stoch,deter,_=rssm.obs_step(stoch,deter,actions,enc(data),data["is_first"])
        feat=rssm.get_feat(stoch,deter)
        if t:
            rd=head(feat);pred.append(rd.mode().squeeze(-1).numpy());p0.append(rd.probs[:,127].numpy())
        if t==250:
            anchor=feat.clone()
        if t==500:break
        dist=actor(feat)
        actions=torch.cat((dist.mode[:4],dist.rsample()[4:]))
        transitions=[env.step(a) for env,a in zip(envs,actions.numpy())]
        obs=[v[0] for v in transitions];truth.append([v[1] for v in transitions])
        assert all(v[2]==(t==499) for v in transitions)
    for env in envs:env.close()
    y,p,pz=map(np.asarray,(truth,pred,p0))
    rows=[]
    for j,mode in enumerate(("mode","sample")):
        v=slice(j*4,j*4+4);yy,pp,zz=y[:,v],p[:,v],pz[:,v]
        ib=np.unravel_index(pp.argmax(),pp.shape)
        rows.append(dict(mode=mode,**summary(pp,zz),n_true_ge01=int((yy>=.1).sum()),
                         both_ge01=int(((yy>=.1)&(pp>=.1)).sum()),real_at_max=float(yy[ib]),
                         mean_return=float(yy.sum(0).mean())))
    return rows,head.requires_grad_(False),anchor


def witness(head,anchor,idx):
    # Independent numerical witness from this model's own physical trajectory.
    fixed=anchor[:,:512].clone(); base=anchor[:,512:].clone()
    assert base.shape==(8,2048) and torch.all(fixed.reshape(8,32,16).sum(2)==1)
    assert (base.abs()<=1).all()
    radius=.05
    torch.manual_seed(720)
    with torch.no_grad():
        rnd=(base[:,None]+torch.empty(8,64,2048).uniform_(-radius,radius)).clamp(-1,1)
        u=head(torch.cat([fixed[:,None].expand(-1,64,-1),rnd],-1)).mode().squeeze(-1)
    x=base.clone().requires_grad_()
    opt=torch.optim.Adam([x],lr=radius/8)
    best=base.clone();best_loss=torch.full((8,),float("inf"))
    for t in range(65):
        loss=-head(torch.cat([fixed,x],1)).log_prob(torch.ones(8,1))
        with torch.no_grad():
            mask=loss<best_loss;best[mask]=x[mask];best_loss=torch.minimum(best_loss,loss)
        if t==64:break
        opt.zero_grad();loss.sum().backward();opt.step()
        with torch.no_grad(): x.clamp_((base-radius).clamp_min(-1),(base+radius).clamp_max(1))
    with torch.no_grad():
        changed=torch.cat([fixed,best],1)
        dist=head(changed)
        assert (best-base).abs().max()<=radius+1e-6
        np.savez_compressed(OUT/f"witness_{idx:02d}.npz",original=anchor.numpy(),constructed=changed.numpy(),
                            pred_before=head(anchor).mode().flatten().numpy(),pred_after=dist.mode().flatten().numpy(),
                            p0_after=dist.probs[:,127].numpy(),random_control=u.numpy())


if __name__=="__main__":
    ps=argparse.ArgumentParser();ps.add_argument("--part",type=int,required=True)
    args=ps.parse_args();torch.set_num_threads(1)
    models,_,_=inputs()
    for j,(i,r) in enumerate((i,r) for i,r in enumerate(models) if r["group"]=="low"):
        if j%3!=args.part:continue
        path=OUT/f"own_{i:02d}.json"
        if not path.exists():
            rows,head,anchor=run_one(Path(r["run"]))
            witness(head,anchor,i)
            tmp=path.with_suffix(".partial");tmp.write_text(json.dumps(dict(model=r,metrics=rows),indent=2));tmp.replace(path)
            print(i,[(x["max"],x["both_ge01"]) for x in rows],flush=True)
