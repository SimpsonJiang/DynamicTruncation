"""Paired retrieval on the same edges and bank indices. CPU, no parameter updates."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT=Path(__file__).resolve().parent
PREV=OUT.parent/"prior3_ckpts_20261125"
sys.path.insert(0,str(PREV))
from run import inputs,load_policy,KEYS,write


@torch.inference_mode()
def evaluate(i,model,eps,data,radius_probe=None):
    a,_=load_policy(Path(model["run"]))
    net=a.rssm
    torch.manual_seed(56789)
    s,d=net.initial(32)
    embed=torch.cat([a.encoder({k:data[k][j:j+32] for k in KEYS}) for j in range(0,501,32)])
    ds,ss,pred,loss=[],[],[],[]
    for j in range(501):
        s,d,_=net.obs_step(s,d,data["action"][j],embed[j],data["is_first"][j])
        ds.append(d);ss.append(s)
        if j%5==4:
            dist=a.reward(net.get_feat(s,d))
            pred.append(dist.mode().flatten())
            loss.append(-dist.log_prob(data["reward"][j,:,None]))
    ds,ss=torch.stack(ds),torch.stack(ss)
    t=torch.arange(3,500,5)
    def prior(start,n):
        s,d=ss[start].flatten(0,1),ds[start].flatten(0,1)
        values=[]
        torch.manual_seed(182)
        for j in range(1,n+1):
            ac=data["action"][start+j].flatten(0,1)
            parts=[net.img_step(x,y,z) for x,y,z in zip(s.split(64),d.split(64),ac.split(64))]
            s=torch.cat([v[0] for v in parts]);d=torch.cat([v[1] for v in parts])
            values.append(F.normalize(d))
        return values
    seq=prior(t-3,4)
    queries={"prev3":seq[2],"curr4":seq[3],"curr3_control":prior(t-2,3)[2]}
    banks={"prev3":F.normalize(ds[t].flatten(0,1)),"curr4":F.normalize(ds[t+1].flatten(0,1))}
    banks["curr3_control"]=banks["curr4"]
    ep=torch.arange(32).repeat(100)
    seed=torch.tensor([int(e["reset_seed"])-31001 for e in eps])[ep]
    L=torch.cat(loss); y=data["reward"][t+1].flatten()
    err=y-torch.cat(pred)
    rows=[]
    for rule in ("legacy","q95_under"):
        gen=torch.Generator().manual_seed(37)
        for test in range(4):
            cal=(test+1)%4
            train=(seed!=test)&(seed!=cal)
            tau=L[train].quantile(.95)
            target=(y>=1)&(err>=.1)&(L>1) if rule=="legacy" else (L>tau)&(err>0)
            for skip in (None,*range(8)):
                # Keep the original bank RNG stream between folds for exact baseline replication.
                valid=train&target
                if skip is not None:valid &= ep//4!=skip
                ix=[]
                for e in range(32):
                    choices=(valid&(ep==e)).nonzero().flatten()
                    ix.extend(choices[torch.randperm(len(choices),generator=gen)[:8]].tolist())
                if skip is not None:continue
                assert len(ix)>=3
                sq={key:(2-2*(queries[key]@bank[ix].T)).clamp_min(0) for key,bank in banks.items()}
                if radius_probe is not None and rule=="q95_under":
                    radius_probe(test, sq["curr4"], ix, L, target, seed, train)
                sq["pair3_4"]=torch.maximum(sq["prev3"],sq["curr4"])
                held=seed==test
                for key,v in sq.items():
                    distance=v.topk(3,largest=False).values.mean(1).sqrt()
                    radius=distance[(seed==cal)&~target].quantile(.05)
                    hit=held&(distance<=radius)
                    tp=int((hit&target).sum())
                    rows.append(dict(run=model["run"],rule=rule,key=key,fold=test,n=800,
                                     bank=len(ix),target=int((held&target).sum()),hits=int(hit.sum()),
                                     tp=tp,radius=float(radius),loss_threshold=float(tau) if rule=="q95_under" else 1.))
    with (PREV/f"run_{i:02d}.csv").open() as f:
        ref=[r for r in csv.DictReader(f) if r["source"]=="all"]
    for r,v in zip([r for r in rows if r["rule"]=="legacy" and r["key"]=="prev3"],ref,strict=True):
        for key,old in (("tp","tp"),("hits","hits"),("target","positive"),("bank","n_bank")):
            assert r[key]==int(v[old])
    if radius_probe is None:
        write(OUT/f"model_{i:02d}.csv",rows)
    print(i,model["run"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--part",type=int,required=True);args=p.parse_args()
    torch.set_num_threads(1)
    models,eps,data=inputs()
    cohort=[r for r in models if "_eps0.05_recoff_" in r["method"] and r["run"].endswith("_1122")]
    assert len(cohort)==12
    for i,m in enumerate(cohort):
        if i%3==args.part:evaluate(i,m,eps,data)
