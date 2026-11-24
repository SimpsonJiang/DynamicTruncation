"""Frozen non-reconstruction checkpoints on shared Hopper proprio episodes. Run from repo root."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "hopper_recon_20261124"))
from decode import KEYS, SHAPES, build
from envs import make_env
from distributions import symlog
from networks import MLPHead
from weight_function import modules
from weight_scan import completed, state

SEEDS = (31001,31002,31003,31004)
SOURCES = {
    "CC low": ("CC_eps0.05_recoff_wasser_symlog_advpositive_only_f64_H15",1,"1122"),
    "CC high": ("CC_eps0.05_recoff_wasser_symlog_advpositive_only_f64_H15",42,"1122"),
    "CQ high": ("CQ_eps0.05_recoff_wasser_symlog_advpositive_only_f64_H15",1,"1122"),
    "CQ off high": ("CQ_eps0.05_recoff_wasser_symlog_advoff_f64_H15",100,"1122"),
    "CQ H32 middle": ("CQ_categorical_quantile_wasser_symlog_advpositive_only_f64_H32",42,"1119"),
    "VE baseline high": ("VE_baseline_H15",42,"1029"),
    "VE sigma low": ("VE_sigma_H15",100,"1028"),
}


def source_path(spec):
    method,seed,date=spec
    return Path("logdir")/method/f"dmc_hopper_hop_proprio_s{seed}_{date}"


def write(name, rows):
    path=OUT/name
    temp=path.with_suffix(".partial")
    with temp.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def inventory():
    rows=[]
    for run,cfg,score in completed():
        if cfg.get("reconstruction",{}).get("enabled",False) or cfg["model"].get("physics_decoder",{}).get("enabled",False):
            continue
        assert "recon_" not in str(run).lower() and "decoder_only" not in str(run).lower()
        assert int(cfg["env"]["steps"])==510000 and cfg["model"]["rep_loss"]=="dreamer"
        assert cfg["model"]["decoder"]["mlp_dist"]["name"]=="symlog_mse"
        keys=state(run).keys()
        assert not any(k.startswith("physics_head.") for k in keys)
        rows.append(dict(run=str(run),method=str(run.parent),date=run.name.split("_")[-1],seed=cfg["seed"],eval=score,
                         group="low" if score<1 else "high" if score>=50 else "middle",
                         producer=str(run) in {str(source_path(s)) for s in SOURCES.values()}))
    write("checkpoints.csv",rows)
    return rows


def collect():
    eligible={row["run"] for row in inventory()}
    arrays=[]
    descriptions=[]
    for label,spec in [*SOURCES.items(),("Uniform random",None)]:
        run=source_path(spec) if spec else source_path(SOURCES["CC high"])
        assert str(run) in eligible
        cfg=OmegaConf.load(run/".hydra/config.yaml")
        cfg.device=cfg.env.device="cpu"
        cfg.env.seed=SEEDS[0]
        envs=[make_env(cfg.env,n) for n in range(len(SEEDS))]
        for env in envs:
            env.unwrapped.render=lambda: np.zeros((1,1,3),dtype=np.uint8)
        if spec:
            enc,rssm,_=modules(run,SHAPES)
            c=cfg.model.actor
            c.device="cpu"; c.shape=[4]; c.dist=c.dist.cont
            actor=MLPHead(c,rssm.feat_size)
            actor.load_state_dict({k[6:]:v for k,v in state(run).items() if k.startswith("actor.")},strict=True)
            actor.eval()
            stoch,deter=rssm.initial(len(SEEDS))
        torch.manual_seed(12345)
        rng=np.random.default_rng(54321)
        history={k:[] for k in (*KEYS,"is_first","action","reward")}
        action=torch.zeros(len(SEEDS),4)
        obs=[env.reset() for env in envs]
        rew=np.zeros(len(SEEDS),dtype=np.float32)
        for step in range(501):
            values={k:torch.from_numpy(np.stack([np.atleast_1d(o[k]) for o in obs])) for k in (*KEYS,"is_first")}
            for k,v in values.items():
                history[k].append(v.numpy())
            history["action"].append(action.numpy());history["reward"].append(rew)
            if step==500:
                break
            if spec:
                stoch,deter,_=rssm.obs_step(stoch,deter,action,enc(values),values["is_first"])
                action=actor(rssm.get_feat(stoch,deter)).mode
            else:
                action=torch.from_numpy(rng.uniform(-1,1,(len(SEEDS),4)).astype(np.float32))
            trans=[env.step(a) for env,a in zip(envs,action.numpy())]
            assert all(t[2]==(step==499) for t in trans)
            obs=[t[0] for t in trans];rew=np.array([t[1] for t in trans])
        for env in envs:
            env.close()
        arrays.append({k:np.stack(vals) for k,vals in history.items()})
        rr=arrays[-1]["reward"][1:]
        for j,seed in enumerate(SEEDS):
            descriptions.append(dict(source=label,run=str(run) if spec else "",reset_seed=seed,episode_return=rr[:,j].sum(),
                                     high_steps=int((rr[:,j]>=1).sum()),zero_steps=int((rr[:,j]==0).sum())))
        print(label,rr.sum(0).round(2),flush=True)
    np.savez_compressed(OUT/"observations.npz",**{k:np.concatenate([x[k] for x in arrays],axis=1) for k in arrays[0]})
    write("episodes.csv",descriptions)


def score(part=0, workers=1):
    with (OUT/"checkpoints.csv").open() as f:
        runs=list(csv.DictReader(f))
    with (OUT/"episodes.csv").open() as f:
        episodes=list(csv.DictReader(f))
    with np.load(OUT/"observations.npz") as f:
        data={k:torch.from_numpy(f[k]) for k in f.files}
    assert data["action"].shape==(501,len(episodes),4)
    assert data["is_first"][0].all() and not data["is_first"][1:].any()
    dest=OUT/"loss_by_episode.csv"
    base=list(csv.DictReader(dest.open())) if dest.exists() else []
    if workers>1:
        dest=OUT/f"loss_part_{part}_of_{workers}.csv"
        rows=list(csv.DictReader(dest.open())) if dest.exists() else []
    else:
        rows=base
    done={r["run"] for r in base}|{r["run"] for r in rows}
    for i,row in enumerate(runs):
        if i%workers!=part or row["run"] in done:continue
        enc,rssm,_,dec=build(Path(row["run"]))
        torch.manual_seed(56789)
        stoch,deter=rssm.initial(len(episodes))
        # Embed ordinary observations in batches; preserve sequential posterior recurrence from reset.
        embed=torch.cat([enc({k:data[k][t:t+32] for k in KEYS}) for t in range(0,501,32)])
        decoded={k:[] for k in (*KEYS,"rootz","rooty","joints")}
        ss,dd=[],[]
        for t in range(501):
            stoch,deter,_=rssm.obs_step(stoch,deter,data["action"][t],embed[t],data["is_first"][t])
            if t==0:continue
            ss.append(stoch);dd.append(deter)
            if len(ss)==16 or t==500:
                outputs=dec(torch.stack(ss),torch.stack(dd))
                for k in KEYS:
                    y=data[k][t-len(ss)+1:t+1]
                    decoded[k].append(-outputs[k].log_prob(y))
                    if k=="position":
                        squared=(outputs[k]._mode-symlog(y)).square()
                        squared=torch.where(squared<outputs[k]._tol,0,squared)
                        torch.testing.assert_close(squared.sum(-1),decoded[k][-1])
                        decoded["rootz"].append(squared[...,0])
                        decoded["rooty"].append(squared[...,1])
                        decoded["joints"].append(squared[...,2:].sum(-1))
                ss.clear();dd.clear()
        losses={k:torch.cat(v).numpy() for k,v in decoded.items()}
        assert all(v.shape==(500,len(episodes)) and np.isfinite(v).all() and (v>=0).all() for v in losses.values())
        for j,ep in enumerate(episodes):
            reward=data["reward"][1:,j].numpy()
            masks={"all":np.ones(500,bool),"zero":reward==0,"positive_small":(reward>0)&(reward<1),"high":reward>=1}
            for subset,mask in masks.items():
                if not mask.any():continue
                parts={k:float(v[mask,j].mean(dtype=np.float64)) for k,v in losses.items()}
                rows.append(dict(run=row["run"],source=ep["source"],reset_seed=ep["reset_seed"],subset=subset,
                                 n=int(mask.sum()),**parts,total=sum(parts[k] for k in KEYS)))
        write(dest.name,rows)
        if i%5==0 or i+1==len(runs):print("scored",i+1,"/",len(runs),flush=True)


def combine(workers):
    dest=OUT/"loss_by_episode.csv"
    rows=list(csv.DictReader(dest.open())) if dest.exists() else []
    known={r["run"] for r in rows}
    parts=list(OUT.glob(f"loss_part_*_of_{workers}.csv"))
    for path in sorted(parts):
        items=list(csv.DictReader(path.open()))
        rows.extend(r for r in items if r["run"] not in known)
        known.update(r["run"] for r in items)
    with (OUT/"checkpoints.csv").open() as f:
        assert known=={r["run"] for r in csv.DictReader(f)}
    assert len(rows)==len({(r["run"],r["source"],r["reset_seed"],r["subset"]) for r in rows})
    write(dest.name,rows)
    for path in parts:
        path.unlink()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("collect","score","combine"))
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--part",type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        if args.stage=="collect":
            collect()
        elif args.stage=="combine":
            combine(args.workers)
        else:
            assert 0<=args.part<args.workers
            score(args.part,args.workers)
