"""Diagnose W1 at exactly the held-reset retrieval queries and replay the depth-3 mask."""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

OUT=Path(__file__).resolve().parent
PREV=OUT.parent/"prior3_ckpts_20261125"
sys.path.insert(0,str(PREV))
from run import check,inputs,write
from truncation import advantage_truncation_score,build_truncation_mask,cal_ens_uncertainty


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def w1(agent,ds):
    return cal_ens_uncertainty(ds,None,"wasser",distance_space=agent.distance_space)


@torch.inference_mode()
def evaluate(i,model,episodes,data):
    trace={}
    rows=check(model,episodes,data,trace)
    ref=read(PREV/f"run_{i:02d}.csv")
    for got,old in zip(rows,ref,strict=True):
        assert all(str(got[k])==old[k] for k in ("fold","source","n_bank","tested","positive","hits","tp","same_source_tp"))
        assert abs(got["radius"]-float(old["radius"]))<1e-6
    a=trace["agent"]
    k=float(a.trunc_kappa.value)
    H=a.imag_horizon
    assert H==15 and a.dynamic_trunc_min_horizon==8 and a.distance_space=="symlog" and a.uncer_metric=="wasser"
    assert a.trunc_kappa.initialized and k>0
    hit,target=trace["hit"],trace["target"]
    tp=hit&target
    ids=tp.nonzero().flatten()
    raw_query=[]
    for x in trace["features"][3].split(128):
        ds=[h(x[:,None,:].expand(-1,2,-1)) for h in a.value]
        raw_query.append(w1(a,ds).flatten())
    raw_query=torch.cat(raw_query)
    assert torch.isfinite(raw_query).all()
    if model["run"]==read(OUT.parent/"state_bank_pilot_20261124/neighbors.csv")[0]["run"]:
        assert int((target&(raw_query>k)).sum())==23
    sample_rows=[]
    for n in range(len(tp)):
        ep=episodes[n%32]
        sample_rows.append(dict(query=n,t=int(trace["t"][n//32]),source=ep["source"],reset=ep["reset_seed"],
                                target=int(target[n]),hit=int(hit[n]),w1=float(raw_query[n]),kappa=k,
                                raw_cross=int(raw_query[n]>k)))
    write(OUT/f"queries_{i:02d}.csv",sample_rows)
    # Original probe stops at departure j=3. Extend just its true positive rows:
    # j=3 uses recorded outgoing action, j>=4 uses checkpoint actor. No further observations.
    a3=data["action"][trace["t"]+1].flatten(0,1)
    torch.manual_seed(1217)
    trials=[]
    pairs=([(0,1)] if a.mixed_value_ensemble else list(itertools.combinations(range(len(a.value)),2)))
    for batch in ids.split(32):
        s,d=trace["stoch"][batch],trace["deter"][batch]
        fs=[v[batch] for v in trace["features"]]
        for j in range(3,H):
            action=a3[batch] if j==3 else a._frozen_actor(fs[-1]).rsample()
            s,d=a._frozen_rssm.img_step(s,d,action)
            fs.append(a.rssm.get_feat(s,d))
        feat=torch.stack(fs,dim=1)
        ds=[v(feat) for v in a.value]
        raw=w1(a,ds)
        torch.testing.assert_close(raw[:,3,0],raw_query[batch],atol=8e-7,rtol=4e-3)
        assert torch.equal(raw[:,3,0]>k,raw_query[batch]>k)
        vals=torch.stack([dist.mode() for dist in ds])
        rew=a._frozen_reward(feat).mode();cont=a._frozen_cont(feat).mean
        for h1,h2 in (pairs if a.adv_scale is not None else pairs[:1]):
            score=raw
            if a.adv_scale is not None:
                assert a.adv_scale.initialized
                v=(vals[h1]+vals[h2])/2
                ret=a._lambda_return(torch.zeros_like(cont),1-cont,rew,v,v,1-1/a.horizon,a.lamb)
                adv=(ret-v[:,:-1]).float()/a.adv_scale.value.clamp_min(a.adv_scale.eps)
                score=advantage_truncation_score(raw,adv,mode=a.adv_trunc_mode,max_factor=a.adv_trunc_max_factor)
            assert torch.isfinite(score).all()
            threshold=raw.new_tensor(k)
            mask=build_truncation_mask(score,threshold,8)
            assert mask[:,3].all()
            base=mask.sum(1).flatten()
            adjusted=score.clone()
            adjusted[:,3]/=1.25
            mild=build_truncation_mask(adjusted,threshold,8).sum(1).flatten()
            adjusted[:,3]=0
            allowed=build_truncation_mask(adjusted,threshold,8).sum(1).flatten()
            flags=(score>k).squeeze(-1)
            first=flags[:,3]&~flags[:,:3].any(1)
            assert (allowed>=mild).all() and (mild>=base).all() and ((allowed==base)|first).all()
            for j,n in enumerate(batch.tolist()):
                trials.append(dict(query=n,head1=h1,head2=h2,raw=float(raw[j,3,0]),score=float(score[j,3,0]),
                                   kappa=k,cross=int(flags[j,3]),first=int(first[j]),base_h=int(base[j]),
                                   mild_gain=int(mild[j]-base[j]),allow_gain=int(allowed[j]-base[j])))
    write(OUT/f"suffix_{i:02d}.csv",trials)
    print(i,len(ids),int((tp&(raw_query>k)).sum()),"raw over",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--part",type=int,required=True);args=p.parse_args()
    torch.set_num_threads(1)
    models,episodes,data=inputs()
    selected=[r for r in models if "_eps0.05_recoff_" in r["method"] and r["run"].endswith("_1122")]
    assert len(selected)==12
    for i,r in enumerate(selected):
        if i%3==args.part:
            evaluate(i,r,episodes,data)
