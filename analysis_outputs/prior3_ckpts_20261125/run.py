"""Repeat the original held-reset, depth-three, action-free retrieval check."""
import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent/"state_bank_pilot_20261124"))
from check_neighbors import inputs, load_policy, KEYS


def write(path, rows):
    tmp=path.with_suffix(".partial")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)


@torch.inference_mode()
def check(model, episodes, data, trace=None):
    agent,_=load_policy(Path(model["run"]))
    rssm=agent.rssm
    torch.manual_seed(56789)
    s,d=rssm.initial(32)
    embed=torch.cat([agent.encoder({k:data[k][i:i+32] for k in KEYS}) for i in range(0,501,32)])
    s0,d0,bank_feat,labels=[],[],[],[]
    for i in range(501):
        s,d,_=rssm.obs_step(s,d,data["action"][i],embed[i],data["is_first"][i])
        if i%5==0 and i<500:
            s0.append(s);d0.append(d)
        if i%5==3:
            bank_feat.append(d)
        if i%5==4:
            y=data["reward"][i]
            dist=agent.reward(rssm.get_feat(s,d))
            labels.append((y>=1)&(y-dist.mode().flatten()>=.1)&(-dist.log_prob(y[:,None])>1))
    target=torch.stack(labels).flatten()
    real=F.normalize(torch.cat(bank_feat))
    s,d=torch.cat(s0),torch.cat(d0)
    t=torch.arange(3,500,5)
    torch.manual_seed(182)
    for j in (2,1,0):
        if trace is not None:
            trace.setdefault("features",[]).append(rssm.get_feat(s,d))
        act=data["action"][t-j].flatten(0,1)
        chunks=[rssm.img_step(st,dt,at) for st,dt,at in zip(s.split(64),d.split(64),act.split(64))]
        s=torch.cat([v[0] for v in chunks]);d=torch.cat([v[1] for v in chunks])
    query=F.normalize(d)
    if trace is not None:
        trace["features"].append(rssm.get_feat(s,d))
        trace.update(agent=agent,stoch=s,deter=d,target=target,t=t,hit=torch.zeros_like(target))
    ep=torch.arange(32).repeat(len(t))
    policy=ep//4
    seeds=torch.tensor([int(v["reset_seed"])-31001 for v in episodes]).repeat(len(t))
    gen=torch.Generator().manual_seed(37)
    folds,detail=[],[]
    for test in range(4):
        cal=(test+1)%4
        base=target&(seeds!=test)&(seeds!=cal)
        # The original script interleaves eight additional bank draws between
        # held-reset folds. Preserve that RNG stream without evaluating those settings.
        for excluded in (None,*range(8)):
            bank=base if excluded is None else base&(policy!=excluded)
            indices=[]
            for e in range(32):
                choices=(bank&(ep==e)).nonzero().flatten()
                indices.extend(choices[torch.randperm(len(choices),generator=gen)[:8]].tolist())
            if excluded is not None:continue
            ids=torch.tensor(indices)
            assert len(ids)>=3
            sq=(2-2*(query@real[ids].T)).clamp_min(0)
            distance=sq.topk(3,largest=False).values.mean(1).sqrt()
            rho=distance[(seeds==cal)&~target].quantile(.05)
            held=seeds==test
            hit=held&(distance<=rho)
            if trace is not None:
                trace["hit"] |= hit
            same=policy==policy[ids[sq.argmin(1)]]
            for src in (-1,*range(8)):
                include=held if src==-1 else held&(policy==src)
                tp=include&hit&target
                row=dict(run=model["run"],eval=model["eval"],group=model["group"],fold=test,
                         source="all" if src==-1 else episodes[4*src]["source"],
                         n_bank=len(ids),radius=float(rho),tested=int(include.sum()),positive=int((include&target).sum()),
                         hits=int((include&hit).sum()),tp=int(tp.sum()),same_source_tp=int((tp&same).sum()))
                (folds if src==-1 else detail).append(row)
    return folds+detail


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--part",type=int,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    models,episodes,data=inputs()
    selected=[r for r in models if "_eps0.05_recoff_" in r["method"] and r["run"].endswith("_1122")]
    assert len(selected)==12
    for i,r in enumerate(selected):
        if i%2!=args.part:continue
        rows=check(r,episodes,data)
        write(OUT/f"run_{i:02d}.csv",rows)
        print(i,r["run"],[sum(x[k] for x in rows[:4]) for k in ("positive","hits","tp")],flush=True)
