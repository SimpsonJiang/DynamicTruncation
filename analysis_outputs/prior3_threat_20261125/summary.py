"""Aggregate with one vote per query; average over CC value-pair randomness."""
import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean

OUT=Path(__file__).resolve().parent


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    original=read(OUT.parent/"prior3_ckpts_20261125/by_checkpoint.csv")
    rows=[]
    for i,r in enumerate(original):
        qs=read(OUT/f"queries_{i:02d}.csv")
        ss=read(OUT/f"suffix_{i:02d}.csv")
        tp=[q for q in qs if q["target"]==q["hit"]=="1"]
        other=[q for q in qs if q["target"]=="0"]
        alltarget=[q for q in qs if q["target"]=="1"]
        assert len(qs)==3200 and len(tp)==int(r["tp"]) and len(alltarget)==int(r["positive"])
        group=defaultdict(list)
        for x in ss:group[x["query"]].append(x)
        assert set(group)=={v["query"] for v in tp}
        count=lambda arr:sum(int(v["raw_cross"]) for v in arr)
        stat=lambda fn:sum(mean(fn(v) for v in vs) for vs in group.values())
        row=dict(run=r["run"],seed=Path(r["run"]).name.split("_s")[-1].split("_")[0],
                 ensemble=Path(r["run"]).parent.name[:2],mode="positive_only" if "positive_only" in r["run"] else "off",
                 eval=r["eval"],tp=len(tp),raw=count(tp),target=len(alltarget),target_raw=count(alltarget),
                 non_target=len(other),non_target_raw=count(other),kappa=qs[0]["kappa"],
                 gate=stat(lambda v:int(v["cross"])),first=stat(lambda v:int(v["first"])),
                 mild=stat(lambda v:int(v["mild_gain"])>0),allow=stat(lambda v:int(v["allow_gain"])>0),
                 suffix_cut=stat(lambda v:int(v["base_h"])<15),
                 mild_steps=stat(lambda v:int(v["mild_gain"])),allow_steps=stat(lambda v:int(v["allow_gain"])))
        assert row["mild"]<=row["allow"]<=row["first"]+1e-8 and row["first"]<=row["gate"]+1e-8 and row["gate"]<=row["raw"]+1e-8
        if i==4:assert row["raw"]==21 and row["target_raw"]==23
        rows.append(row)
    with (OUT/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    keys=("tp","raw","gate","first","mild","allow","suffix_cut","mild_steps","allow_steps","target","target_raw","non_target","non_target_raw")
    for r in rows:print(r["ensemble"],r["mode"],r["seed"],*[round(r[k],2) for k in keys[:7]])
    for g in ("all","CC","CQ"):
        print(g,{k:round(sum(r[k] for r in rows if g=="all" or r["ensemble"]==g),3) for k in keys})


if __name__=="__main__":main()
