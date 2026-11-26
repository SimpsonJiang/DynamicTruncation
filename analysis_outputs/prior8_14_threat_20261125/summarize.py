import csv
from collections import defaultdict
from pathlib import Path

OUT=Path(__file__).resolve().parent
KEYS=("tested","targets","hits","tp","raw_cross","score_cross","kept","lost","earlier","first","single_mild",
      "joint_mild","joint_free","added_positions","added_target_all","all_targets_lost","all_positions_lost")


def aggregate(rows,field):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r[field] if field else "all"].append(r)
    results=[]
    for label,rs in grouped.items():
        row={field or "scope":label,**{k:round(sum(float(r[k]) for r in rs),4) for k in KEYS}}
        if field=="run":
            row.update(final_eval=float(rs[0]["eval"]),ensemble=rs[0]["family"],
                       seed=Path(label).name.split("_s")[-1].split("_")[0])
        row.update(recall=row["tp"]/row["targets"],precision=row["tp"]/row["hits"],
                   lost_fraction=row["lost"]/row["tp"],single_mild_fraction=row["single_mild"]/row["tp"],
                   first_fraction=row["first"]/row["tp"],joint_mild_fraction=row["joint_mild"]/row["tp"],
                   expected_lost_eps05=.95*row["lost"],expected_joint_mild_eps05=.95*row["joint_mild"])
        results.append(row)
    return results


def main():
    rows=[]
    for p in sorted(OUT.glob("run_*.csv")):
        with p.open() as stream:rs=list(csv.DictReader(stream))
        assert len(rs)==7 and all(int(r["tested"])==98*32 for r in rs)
        for r in rs:
            r["family"]=Path(r["run"]).parent.name[:2]
            assert float(r["single_mild"])<=float(r["joint_mild"])+1e-6<=float(r["joint_free"])+2e-6
            assert float(r["joint_free"])<=float(r["lost"])+1e-6
        rows+=rs
    assert len(rows)==84
    for name,field in (("by_depth","depth"),("by_checkpoint","run"),("by_family","family"),("overall",None)):
        values=aggregate(rows,field)
        with (OUT/f"{name}.csv").open("w",newline="") as stream:
            w=csv.DictWriter(stream,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
        if name in ("by_depth","overall","by_family"):
            for v in values:print(v)


if __name__=="__main__":main()
