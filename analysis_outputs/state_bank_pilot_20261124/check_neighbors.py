"""Fixed-checkpoint retrieval check, with disjoint reset seeds for bank/calibration/test."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"hopper_paired_losses_20261124"))
from score import inputs,KEYS
from decode import SHAPES
from probe import load_policy
from truncation import cal_ens_uncertainty


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    models,episodes,data=inputs()
    run=next(r["run"] for r in models if "CC_eps0.05_recoff_wasser_symlog_advpositive_only_f64_H15/" in r["run"] and "_s1_1122" in r["run"])
    agent,_=load_policy(Path(run))
    enc,rssm,head=agent.encoder,agent.rssm,agent.reward
    torch.manual_seed(56789)
    s,d=rssm.initial(32)
    # At time t the observed arrival reward is in data[t]; the outgoing action is data[t+1].
    embed=torch.cat([enc({k:data[k][i:i+32] for k in KEYS}) for i in range(0,501,32)])
    ds,ss,means,losses=[],[],[],[]
    for t in range(501):
        s,d,_=rssm.obs_step(s,d,data["action"][t],embed[t],data["is_first"][t])
        ds.append(d);ss.append(s)
        dist=head(rssm.get_feat(s,d))
        means.append(dist.mode().squeeze(-1))
        losses.append(-dist.log_prob(data["reward"][t,:,None]))
    # Every fifth departure from decision 3 onwards. All three depths use the same queries.
    t=torch.arange(3,500,5)
    dz=torch.stack(ds);sz=torch.stack(ss)
    actual=F.normalize(dz[t].flatten(0,1))
    a=data["action"][t+1].flatten(0,1)
    y=data["reward"][t+1].flatten()
    pred=torch.stack(means)[t+1].flatten()
    loss=torch.stack(losses)[t+1].flatten()
    target=(y>=1)&(y-pred>=.1)&(loss>1)
    seed=torch.tensor([int(ep["reset_seed"])-31001 for ep in episodes]).repeat(len(t))
    ep=torch.arange(32).repeat(len(t))
    policy=ep//4
    q=[actual]
    # Three prior steps with the real recorded actions; no observations after the start.
    s3=sz[t-3].flatten(0,1);d3=dz[t-3].flatten(0,1)
    torch.manual_seed(182)
    for j in (2,1,0):
        parts=[rssm.img_step(sb,db,ab) for sb,db,ab in zip(s3.split(64),d3.split(64),data["action"][t-j].flatten(0,1).split(64))]
        s3=torch.cat([p[0] for p in parts]);d3=torch.cat([p[1] for p in parts])
    q.append(F.normalize(d3))
    cross=[]
    kappa=float(agent.trunc_kappa.value)
    for depth,z in ((0,rssm.get_feat(sz[t].flatten(0,1),dz[t].flatten(0,1))),(3,rssm.get_feat(s3,d3))):
        scores=[]
        for block in z.split(128):
            ds_=[v(block[:,None,:].expand(-1,2,-1)) for v in agent.value]
            scores.append(cal_ens_uncertainty(ds_,None,"wasser",distance_space="symlog").flatten())
        u=torch.cat(scores)
        cross.append(u)
        print("raw W1",depth,"kappa",kappa,"target crossings",int(((u>kappa)&target).sum()),
              "of",int(target.sum()),"other crossings",int(((u>kappa)&~target).sum()),"of",int((~target).sum()),flush=True)
    gen=torch.Generator().manual_seed(37)
    rows=[]
    for test in range(4):
        cal=(test+1)%4
        for exclude in (False,True):
            for src in (range(8) if exclude else [-1]):
                bank=(seed!=test)&(seed!=cal)&target
                valid_cal=(seed==cal)&~target
                valid_test=seed==test
                if exclude:
                    bank &= policy!=src
                    valid_cal &= policy!=src
                    valid_test &= policy==src
                candidates=[]
                for e in range(32):
                    choices=(bank&(ep==e)).nonzero().flatten()
                    candidates.extend(choices[torch.randperm(len(choices),generator=gen)[:8]].tolist())
                ids=torch.tensor(candidates)
                assert len(ids)>=3
                action_sq=torch.cdist(a,a[ids]).square()/a.shape[-1]
                for depth,z in zip((0,3),q):
                    latent_sq=(2-2*(z@actual[ids].T)).clamp_min(0)
                    for weight in (0.,.25):
                        D=(latent_sq+weight*action_sq).topk(3,largest=False).values.mean(1).sqrt()
                        rho=D[valid_cal].quantile(.05)
                        hit=valid_test&(D<=rho); tp=hit&target
                        u=cross[0 if depth==0 else 1]
                        rows.append(dict(run=run,fold=test,exclude_source=exclude,source=src,n_bank=len(ids),
                                         depth=depth,action_weight=weight,radius=rho.item(),tested=int(valid_test.sum()),
                                         positive=int((target&valid_test).sum()),hits=int(hit.sum()),tp=int(tp.sum()),
                                         kappa=kappa,target_raw_cross=int((target&valid_test&(u>kappa)).sum()),
                                         tp_raw_cross=int((tp&(u>kappa)).sum()),
                                         tp_in_1p25_band=int((tp&(u>kappa)&(u<=1.25*kappa)).sum())))
    with (OUT/"neighbors.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for exclude in (False,True):
        for depth in (0,3):
            for weight in (0.,.25):
                g=[r for r in rows if (r["exclude_source"],r["depth"],r["action_weight"])==(exclude,depth,weight)]
                n,p,h,tp=[sum(r[k] for r in g) for k in ("tested","positive","hits","tp")]
                print(exclude,depth,weight,n,p,h,tp,round(tp/h,3) if h else None,round(tp/p,3),flush=True)


if __name__=="__main__":
    main()
