"""Paired counterfactual masks on the previous prior-depth 8–14 test."""
import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

OUT=Path(__file__).resolve().parent
PREV=OUT.parent/"prior8_14_threat_20261125"
spec=importlib.util.spec_from_file_location("prior8_retest",PREV/"run.py")
experiment=importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def compare(i,model,scores,k,tail_hits,targets,fold,early_dist,baseline_rows,radii,extra=None):
    for name,rows in [(f"run_{i:02d}.csv",baseline_rows),(f"fold_radius_{i:02d}.csv",radii)]:
        for old,new in zip(read(PREV/name),rows,strict=True):
            for field,v in new.items():
                if field=="run":assert old[field]==v
                else:assert np.isclose(float(old[field]),float(v),rtol=0,atol=1e-7),(i,field,old[field],v)
    hits=tail_hits.clone()
    early_radii=[]
    for j in range(8):
        for test in range(4):
            d=early_dist[:,j,test]
            neg=(fold==(test+1)%4)&~targets[:,j]
            rho=d[neg].quantile(.05)
            hits[:,j]|=(fold==test)&(d<=rho)
            early_radii.append(dict(depth=j,fold=test,radius=float(rho)))
    if extra is not None:
        for old,new in zip(read(OUT/f"early_radii_{i:02d}.csv"),early_radii,strict=True):
            assert all(np.isclose(float(old[key]),float(val),rtol=0,atol=1e-7) for key,val in new.items())
        extra(i,model,scores,k,hits,targets)
        return
    experiment.write(OUT/f"early_radii_{i:02d}.csv",early_radii)
    def mask(s):
        return experiment.build_truncation_mask(s.reshape(-1,15,1),k,8).reshape_as(s)
    base=mask(scores)
    late_flag=tail_hits.any(1,keepdim=True)
    any_flag=hits.any(1,keepdim=True)
    tail_targets=targets[:,8:]
    tail_tp=tail_targets&hits[:,8:]
    candidates={
        "tail_hit_steps":(tail_hits,late_flag),
        "whole_if_tail_hit":(late_flag,late_flag),
        "all_hit_steps":(hits,any_flag),
        "whole_if_any_hit":(any_flag,any_flag),
    }
    count=lambda x:float(x.sum())/scores.size(0)
    rows=[];trajs=[]
    for label,(protect,trigger) in candidates.items():
        result=mask(torch.where(protect,scores/1.25,scores))
        added=result&~base
        assert (result>=base).all() and not added[:,:,:8].any()
        assert not (added&~trigger).any()
        if label=="tail_hit_steps":
            point_reference=result
        elif label=="whole_if_tail_hit":
            assert (result>=point_reference).all()
            whole_late=result
        elif label=="all_hit_steps":
            point_full=result
        else:
            assert (result>=whole_late).all() and (result>=point_full).all()
        trajs.append(dict(run=model["run"],rule=label,trajectories=len(fold),triggered=int(trigger.sum()),
                          longer=count(added.any(2)),base_length=count(base)/len(fold),
                          new_length=count(result)/len(fold)))
        for jj in range(7):
            j=jj+8;tp=tail_tp[:,jj];y=tail_targets[:,jj];new=added[:,:,j]
            row=dict(run=model["run"],eval=model["eval"],rule=label,depth=j,tp=int(tp.sum()),
                     lost_tp=count(tp&~base[:,:,j]),rescued_tp=count(new&tp),added=count(new),
                     added_target=count(new&y),added_nontarget=count(new&~y),
                     lost_target=count(~base[:,:,j]&y),lost=count(~base[:,:,j]))
            assert abs(row["added"]-row["added_target"]-row["added_nontarget"])<1e-5
            if label=="tail_hit_steps":
                prev=baseline_rows[jj]
                for x,ykey in [("rescued_tp","joint_mild"),("added","added_positions"),("added_target","added_target_all")]:
                    assert abs(row[x]-prev[ykey])<1e-6
            rows.append(row)
    experiment.write(OUT/f"depth_{i:02d}.csv",rows)
    experiment.write(OUT/f"trajectory_{i:02d}.csv",trajs)
    print(i,model["run"],"complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--part",type=int,required=True);args=parser.parse_args()
    torch.set_num_threads(1)
    models,episodes,data=experiment.inputs()
    selected=[m for m in models if "_eps0.05_recoff_" in m["method"] and m["run"].endswith("_1122")]
    assert len(selected)==12
    for i,m in enumerate(selected):
        if i%3==args.part:experiment.evaluate(i,m,episodes,data,replay_extra=compare)
