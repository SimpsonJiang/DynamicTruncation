"""Probe frozen Hopper reward heads on real posteriors, imagined successors and constructed features."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

OUT=Path(__file__).resolve().parent
PAIRED=OUT.parent/"hopper_paired_losses_20261124"
sys.path.insert(0,str(PAIRED))
from score import inputs,KEYS
from weight_function import modules
from weight_scan import state
from networks import MLPHead
from decode import SHAPES


def summary(pred,p0):
    assert np.isfinite(pred).all() and np.isfinite(p0).all()
    return dict(n=pred.size,min=float(pred.min()),max=float(pred.max()),mean=float(pred.mean()),
                q99=float(np.quantile(pred,.99)),q999=float(np.quantile(pred,.999)),
                exact_zero=int((pred==0).sum()),above_eps=int((pred>=1e-6).sum()),
                above01=int((pred>=.01).sum()),above10=int((pred>=.1).sum()),
                above50=int((pred>=.5).sum()),above1=int((pred>=1).sum()),p0=float(p0.mean(dtype=np.float64)))


@torch.no_grad()
def natural(i,run,data,episodes):
    enc,rssm,head=modules(run,SHAPES)
    cfg=OmegaConf.load(run/".hydra/config.yaml")
    cfg.device=cfg.model.actor.device="cpu"
    cfg.model.actor.shape=[4]
    cfg.model.actor.dist=cfg.model.actor.dist.cont
    actor=MLPHead(cfg.model.actor,rssm.feat_size)
    actor.load_state_dict({k[6:]:v for k,v in state(run).items() if k.startswith("actor.")},strict=True)
    actor.eval()
    head.requires_grad_(False)
    torch.manual_seed(56789)
    embed=torch.cat([enc({k:data[k][t:t+32] for k in KEYS}) for t in range(0,501,32)])
    stoch,deter=rssm.initial(32)
    predictions=[]; probs=[]; seeds_s=[];seeds_d=[]
    for t in range(501):
        stoch,deter,_=rssm.obs_step(stoch,deter,data["action"][t],embed[t],data["is_first"][t])
        if t==0:continue
        dist=head(rssm.get_feat(stoch,deter))
        predictions.append(dist.mode().squeeze(-1)); probs.append(dist.probs[:,127])
        if t%50==0:
            seeds_s.append(stoch);seeds_d.append(deter)
    real=torch.stack(predictions).numpy()
    p0=torch.stack(probs).numpy()
    truth=data["reward"][1:].numpy()
    with np.load(PAIRED/"steps"/f"{i:02d}.npz") as prev:
        np.testing.assert_allclose(abs(real-truth),prev["reward_mae"],atol=3e-5,rtol=2e-5)
    masks={"all":np.ones_like(truth,bool),"zero":truth==0,"positive":truth>0,"ge_0.1":truth>=.1,"high":truth>=1}
    rows=[]
    for name,mask in masks.items():
        result=summary(real[mask],p0[mask]);result["mean_true"]=float(truth[mask].mean())
        rows.append(dict(domain="posterior",subset=name,**result))
    predmask=real>=.1
    counts=dict(pred_ge_point1=int(predmask.sum()),true_ge_point1=int(masks["ge_0.1"].sum()),
                true_and_pred_ge_point1=int((predmask & masks["ge_0.1"]).sum()),
                zero_but_pred_ge_point1=int((predmask & masks["zero"]).sum()))
    best=np.unravel_index(real.argmax(),real.shape)
    witness=dict(decision=int(best[0]+1),source=episodes[best[1]]["source"],reset=int(episodes[best[1]]["reset_seed"]),
                 prediction=float(real[best]),truth=float(truth[best]),p0=float(p0[best]))
    init_s=torch.cat(seeds_s);init_d=torch.cat(seeds_d)
    s,d=init_s,init_d
    torch.manual_seed(8642)
    imag=[];ip=[]
    for _ in range(15):
        act=actor(rssm.get_feat(s,d)).rsample()
        s,d=rssm.img_step(s,d,act)
        dist=head(rssm.get_feat(s,d))
        imag.append(dist.mode().squeeze(-1)); ip.append(dist.probs[:,127])
    imagined=torch.stack(imag).numpy()
    rows.append(dict(domain="imagination",subset="all",**summary(imagined,torch.stack(ip).numpy())))
    return head,init_s,init_d,rows,counts,witness


def construct(head,s,d):
    # 32 actual starts at decision 250 (one per episode); hold one-hot block fixed.
    start=d[128:160].clone()
    onehot=s[128:160].flatten(1).clone()
    assert (start.abs()<=1.000001).all()
    results=[]
    baseline=head(torch.cat([onehot,start],1)).mode().flatten().detach()
    for radius in (.05,.2,2.0):
        x=start.clone().requires_grad_()
        opt=torch.optim.Adam([x],lr=radius/8)
        lower=(start-radius).clamp_min(-1);upper=(start+radius).clamp_max(1)
        y=torch.ones((len(start),1))
        best_loss=torch.full((len(start),),float("inf"))
        best_x=start.clone()
        for step in range(65):
            dist=head(torch.cat([onehot,x],1))
            loss=-dist.log_prob(y)
            with torch.no_grad():
                better=loss<best_loss
                best_x[better]=x[better]
                best_loss=torch.minimum(best_loss,loss)
            if step==64:break
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
            with torch.no_grad():x.clamp_(lower,upper)
        with torch.no_grad():
            dist=head(torch.cat([onehot,best_x],1))
            pred=dist.mode().flatten()
            assert ((best_x-start).abs()<=radius+1e-6).all() and (best_x.abs()<=1).all()
            idx=int((pred-1).abs().argmin())
            results.append(dict(radius=radius,baseline_median=float(baseline.median()),median=float(np.median(pred.numpy())),
                                max=float(pred.max()),above01=int((pred>=.1).sum()),above05=int((pred>=.5).sum()),
                                near1=int(((pred-1).abs()<.1).sum()),n=len(start),example_row=idx,
                                example_pred=float(pred[idx]),example_p0=float(dist.probs[idx,127]),
                                example_delta_inf=float((best_x[idx]-start[idx]).abs().max())))
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--part",required=True,type=int)
    args=parser.parse_args()
    torch.set_num_threads(1)
    models,episodes,data=inputs()
    controls={r["run"] for r in models if r["producer"]=="True" and r["group"]=="high"}
    selected=[(i,r) for i,r in enumerate(models) if r["group"]=="low" or r["run"] in controls]
    for j,(i,r) in enumerate(selected):
        if j%3!=args.part:continue
        dest=OUT/f"model_{i:02d}.json"
        if dest.exists():continue
        head,s,d,rows,counts,witness=natural(i,Path(r["run"]),data,episodes)
        found=construct(head,s,d)
        tmp=dest.with_suffix(".partial")
        tmp.write_text(json.dumps(dict(model=r,metrics=rows,counts=counts,max_observed=witness,constructed=found),indent=2))
        tmp.replace(dest)
        print(i,r["group"],witness["prediction"],found[-1]["median"],flush=True)
