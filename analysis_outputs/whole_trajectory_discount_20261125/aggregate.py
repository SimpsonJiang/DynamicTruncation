"""Pool matched model × rollout × depth instances, retaining equal critic-pair weights."""
import csv
from collections import defaultdict
from pathlib import Path

OUT=Path(__file__).resolve().parent


def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def load(pattern):
    files=sorted(OUT.glob(pattern))
    assert len(files)==12
    rows=[]
    for p in files:
        with p.open() as f:rows.extend(csv.DictReader(f))
    return rows


def pool(rows,keys):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    results=[]
    for key,rs in groups.items():
        out=dict(zip(keys,key))
        for field in ("tp","lost_tp","rescued_tp","added","added_target","added_nontarget","lost_target","lost"):
            out[field]=round(sum(float(r[field]) for r in rs),5)
        out["recovery"]=out["rescued_tp"]/out["lost_tp"] if out["lost_tp"] else None
        out["target_recovery"]=out["added_target"]/out["lost_target"] if out["lost_target"] else None
        out["target_share_of_added"]=out["added_target"]/out["added"] if out["added"] else None
        out["expected_rescued_with_eps05"]=.95*out["rescued_tp"]
        if "run" in keys:
            out["eval"]=rs[0]["eval"]
        results.append(out)
    return results


def main():
    rows=load("depth_*.csv");trajs=load("trajectory_*.csv")
    assert len(rows)==12*7*4 and len(trajs)==12*4
    for r in rows:r["ensemble"]=Path(r["run"]).parent.name[:2]
    indexed={(r["run"],r["depth"],r["rule"]):r for r in rows}
    assert len(indexed)==len(rows)
    for r in rows:
        if r["rule"]=="whole_if_any_hit":
            restricted=indexed[r["run"],r["depth"],"whole_if_tail_hit"]
            assert abs(float(r["rescued_tp"])-float(restricted["rescued_tp"]))<1e-6
    total=pool(rows,["rule"])
    for row in total:
        tr=[r for r in trajs if r["rule"]==row["rule"]]
        for k in ("trajectories","triggered","longer"):row[k]=round(sum(float(r[k]) for r in tr),5)
        assert row["tp"]==19236 and abs(row["lost_tp"]-7044.7)<1e-5
        assert row["trajectories"]==12*3136
        assert abs(sum((float(r["new_length"])-float(r["base_length"]))*int(r["trajectories"]) for r in tr)-row["added"])<1e-4
        print(row)
    write("overall.csv",total)
    for field in ("depth","ensemble","run"):
        write(f"by_{field}.csv",pool(rows,["rule",field]))


if __name__=="__main__":main()
