import csv
from collections import defaultdict
from pathlib import Path

OUT=Path(__file__).resolve().parent
PREV=OUT.parent/"whole_trajectory_discount_20261125"
FIELDS=("tp","lost_tp","rescued_tp","added","added_target","added_nontarget")


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def pool(rows,fields):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in fields)].append(r)
    out=[]
    for key,rs in groups.items():
        v=dict(zip(fields,key))
        v.update({k:round(sum(float(r[k]) for r in rs),6) for k in FIELDS})
        v["recovery"]=v["rescued_tp"]/v["lost_tp"] if v["lost_tp"] else None
        v["target_share_added"]=v["added_target"]/v["added"] if v["added"] else None
        assert abs(v["added_target"]+v["added_nontarget"]-v["added"])<1e-6
        if "run" in fields:v["eval"]=rs[0]["eval"]
        out.append(v)
    return out


def main():
    files=sorted(OUT.glob("depth_*.csv"))
    assert len(files)==12
    rows=[r for f in files for r in read(f)]
    assert len({(r["run"],r["scope"],r["depth"]) for r in rows})==len(rows)==168
    tr=[r for path in sorted(OUT.glob("traj_*.csv")) for r in read(path)]
    assert len(tr)==24
    total=pool(rows,["scope"])
    old={r["rule"]:r for r in read(PREV/"overall.csv")}
    for r in total:
        rr=[x for x in tr if x["scope"]==r["scope"]]
        for k in ("trajectories","trigger","multi","discounted_positions","longer"):
            r[k]=round(sum(float(x[k]) for x in rr),6)
        ref=old["whole_if_"+r["scope"]+"_hit"]
        assert r["trigger"]==float(ref["triggered"]) and r["tp"]==float(ref["tp"])
        assert abs(r["added"]-sum(float(x["added"]) for x in rr))<1e-5
        assert r["rescued_tp"]==float(ref["rescued_tp"])
        for k in ("added","added_target","added_nontarget"):
            r["saved_vs_whole_"+k]=round(float(ref[k])-r[k],6)
        print(r)
    write("overall.csv",total)
    write("by_depth.csv",pool(rows,["scope","depth"]))
    write("by_run.csv",pool(rows,["scope","run"]))


if __name__=="__main__":main()
