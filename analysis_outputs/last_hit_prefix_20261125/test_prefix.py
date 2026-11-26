"""Frozen-model counterfactual: discount through the last hit, once per position."""
import argparse
import sys
from functools import partial
from pathlib import Path

import torch

OUT=Path(__file__).resolve().parent
PREV=OUT.parent/"whole_trajectory_discount_20261125"
sys.path.insert(0,str(PREV))
import whole


def calculate(i,model,scores,k,hits,targets):
    def mask(s):
        return whole.experiment.build_truncation_mask(s.reshape(-1,15,1),k,8).reshape_as(s)
    base=mask(scores)
    count=lambda q:float(q.sum())/len(scores)
    index=torch.arange(15)[None,:]
    rows=[]
    trajectories=[]
    reference=whole.read(PREV/f"depth_{i:02d}.csv")
    for scope in ("any","tail"):
        test_hits=hits if scope=="any" else hits&(index>=8)
        last=torch.where(test_hits,index,-1).amax(dim=1,keepdim=True)
        multiple=test_hits.sum(1)>1
        flag=last>=0
        protect=index<=last
        assert torch.equal(protect,test_hits.flip([1]).int().cumsum(1).flip([1])>0)
        adjusted=torch.where(protect,scores/1.25,scores)
        prefix=mask(adjusted)
        full=mask(torch.where(flag,scores/1.25,scores))
        local=mask(torch.where(test_hits,scores/1.25,scores))
        assert (prefix>=local).all() and (full>=prefix).all()
        assert not ((prefix!=full)&protect).any() and not ((prefix!=base)&~flag).any()
        added=prefix&~base
        trajectories.append(dict(run=model["run"],scope=scope,trajectories=len(hits),trigger=int(flag.sum()),
                                 multi=int(multiple.sum()),discounted_positions=int(protect.sum()),
                                 longer=count(added.any(-1)),added=count(added),whole_added=count(full&~base)))
        for j in range(8,15):
            h=hits[:,j]; y=targets[:,j]; tp=h&y; new=added[:,:,j]
            ref=next(r for r in reference if r["rule"]==f"whole_if_{scope}_hit" and int(r["depth"])==j)
            for key,v in (("tp",int(tp.sum())),("lost_tp",count(tp&~base[:,:,j])),
                          ("added",count(full[:,:,j]&~base[:,:,j])),("rescued_tp",count(tp&new)),
                          ("added_target",count(full[:,:,j]&~base[:,:,j]&y))):
                assert abs(float(ref[key])-v)<1e-6,(i,j,scope,key)
            rows.append(dict(run=model["run"],eval=model["eval"],scope=scope,depth=j,tp=int(tp.sum()),
                             lost_tp=count(tp&~base[:,:,j]),rescued_tp=count(tp&new),added=count(new),
                             added_target=count(new&y),added_nontarget=count(new&~y)))
    whole.experiment.write(OUT/f"depth_{i:02d}.csv",rows)
    whole.experiment.write(OUT/f"traj_{i:02d}.csv",trajectories)
    print(i,"checked",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--part",type=int,required=True);args=p.parse_args()
    torch.set_num_threads(1)
    models,episodes,data=whole.experiment.inputs()
    selected=[m for m in models if "_eps0.05_recoff_" in m["method"] and m["run"].endswith("_1122")]
    assert len(selected)==12
    for i,m in enumerate(selected):
        if i%3==args.part:
            whole.experiment.evaluate(i,m,episodes,data,replay_extra=partial(whole.compare,extra=calculate))
