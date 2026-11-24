"""Extract actual logged observation decoder losses, with each completed run equally weighted."""
import csv
import json
from collections import Counter

import numpy as np
from collect import OUT, KEYS
from weight_scan import completed


def write(name, rows):
    with (OUT/name).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    windows=[]
    for run,cfg,score in completed():
        assert cfg["model"]["rep_loss"]=="dreamer" and cfg["env"]["steps"]==510000
        assert cfg["model"]["decoder"]["mlp_dist"]["name"]=="symlog_mse"
        assert cfg["model"]["loss_scales"]["recon"]==1
        logs=[]
        physics=[]
        for line in (run/"metrics.jsonl").read_bytes().splitlines(keepends=True):
            if line.endswith(b"\n") and b'"train/loss/position"' in line:
                row=json.loads(line)
                logs.append([row["step"],*[row[f"train/loss/{k}"] for k in KEYS]])
                if "train/loss/physics" in row:
                    physics.append((row["step"],row["train/loss/physics"]))
        logs=np.asarray(logs)
        assert np.isfinite(logs).all() and (np.diff(logs[:,0])>0).all()
        for lo,hi in [(0,100000),(100000,200000),(200000,300000),(300000,400000),(400000,510001)]:
            values=logs[(logs[:,0]>=lo)&(logs[:,0]<hi),1:]
            auxiliary=[v for step,v in physics if lo<=step<hi]
            assert len(values)
            windows.append(dict(run=str(run),seed=cfg["seed"],final_eval=score,
                                group="low" if score<1 else "high" if score>=50 else "middle",
                                start=lo,end_exclusive=hi,n_logged=len(values),
                                **dict(zip(KEYS,values.mean(0))),total=values.sum(1).mean(),
                                auxiliary_physics=np.mean(auxiliary) if auxiliary else None))
    write("training_windows.csv",windows)
    tail=[r for r in windows if r["start"]==400000]
    print(Counter(r["group"] for r in tail))
    for label,selected in [("low",lambda x:x<1),("nonlow",lambda x:x>=1),("high",lambda x:x>=50),("middle",lambda x:1<=x<50)]:
        for start in (0,100000,200000,300000,400000):
            group=[r for r in windows if r["start"]==start and selected(r["final_eval"])]
            print(label,start,len(group),*[round(np.median([r[k] for r in group]),5) for k in (*KEYS,"total")])


if __name__=="__main__":
    main()
