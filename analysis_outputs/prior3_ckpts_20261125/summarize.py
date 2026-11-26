"""Summarize four held-reset folds and check the exact reference run."""
import csv
from pathlib import Path
from statistics import median

OUT=Path(__file__).resolve().parent


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def main():
    files=sorted(OUT.glob("run_*.csv"))
    assert len(files)==12
    reference=[x for x in read(OUT.parent/"state_bank_pilot_20261124/neighbors.csv")
               if (x["exclude_source"],x["depth"],x["action_weight"])==("False","3","0.0")]
    summary=[]
    for path in files:
        rows=read(path)
        overall=[r for r in rows if r["source"]=="all"]
        assert len(overall)==4 and {r["fold"] for r in overall}=={"0","1","2","3"}
        for r in overall:
            assert int(r["tested"])==800
            detail=[v for v in rows if v["source"]!="all" and v["fold"]==r["fold"]]
            assert len(detail)==8
            for key in ("tested","positive","hits","tp","same_source_tp"):
                assert int(r[key])==sum(int(v[key]) for v in detail)
        name=overall[0]["run"]
        if name==reference[0]["run"]:
            for r,ref in zip(overall,reference):
                for k in ("fold","tested","positive","hits","tp","n_bank"):
                    assert r[k]==ref[k],(k,r[k],ref[k])
                assert abs(float(r["radius"])-float(ref["radius"]))<1e-6
        n,p,h,tp,same=[sum(int(r[k]) for r in overall) for k in ("tested","positive","hits","tp","same_source_tp")]
        summary.append(dict(run=name,eval=float(overall[0]["eval"]),group=overall[0]["group"],tested=n,
                            positive=p,hits=h,tp=tp,recall=tp/p,precision=tp/h,
                            false_positive_rate=(h-tp)/(n-p),prevalence=p/n,same_source_tp=same))
    assert len({r["run"] for r in summary})==12 and any(r["run"]==reference[0]["run"] for r in summary)
    with (OUT/"by_checkpoint.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    for r in summary:
        print(r["run"],r["positive"],r["hits"],r["tp"],round(r["recall"],4),round(r["precision"],4),r["same_source_tp"])
    for name,ls in (("all",summary),("other 11",[r for r in summary if r["run"]!=reference[0]["run"]])):
        print(name,"median recall/precision",*[median(r[k] for r in ls) for k in ("recall","precision")],
              "same-source true positives",sum(r["same_source_tp"] for r in ls),sum(r["tp"] for r in ls))


if __name__=="__main__":
    main()
