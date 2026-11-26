import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

OUT=Path(__file__).resolve().parent
fields=("prev3","curr4","curr3_control","pair3_4")


def save(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    groups=defaultdict(list)
    fs=sorted(OUT.glob("model_*.csv"))
    assert len(fs)==12
    for p in fs:
        with p.open() as f:
            for r in csv.DictReader(f):
                groups[r["run"],r["rule"],r["key"]].append(r)
    rows=[]
    for (run,rule,key),rs in groups.items():
        assert len(rs)==4 and sum(int(r["n"]) for r in rs)==3200
        n,h,tp=[sum(int(r[k]) for r in rs) for k in ("target","hits","tp")]
        rows.append(dict(run=run,rule=rule,key=key,targets=n,hits=h,tp=tp,precision=tp/h,recall=tp/n,
                         f1=2*tp/(h+n),fp_rate=(h-tp)/(3200-n)))
    save(OUT/"by_checkpoint.csv",rows)
    summary=[]
    for rule in ("legacy","q95_under"):
        bykey={k:sorted([r for r in rows if (r["rule"],r["key"])==(rule,k)],key=lambda r:r["run"]) for k in fields}
        for k,rs in bykey.items():
            base=bykey["prev3"]
            assert all(a["targets"]==b["targets"] for a,b in zip(rs,base))
            n,h,tp=[sum(r[m] for r in rs) for m in ("targets","hits","tp")]
            summary.append(dict(rule=rule,key=k,ckpts=len(rs),targets=n,hits=h,tp=tp,
                                pooled_recall=tp/n,pooled_precision=tp/h,pooled_f1=2*tp/(n+h),
                                median_recall=median(r["recall"] for r in rs),median_precision=median(r["precision"] for r in rs),
                                recall_wins=sum(a["tp"]>b["tp"] for a,b in zip(rs,base)),
                                precision_wins=sum(a["precision"]>b["precision"] for a,b in zip(rs,base)),
                                f1_wins=sum(a["f1"]>b["f1"] for a,b in zip(rs,base))))
    save(OUT/"overall.csv",summary)
    for r in summary:
        print(r["rule"],r["key"],r["targets"],r["hits"],r["tp"],
              *[round(r[k],4) for k in ("pooled_precision","pooled_recall","pooled_f1","median_recall")],
              "wins",r["recall_wins"],r["f1_wins"])


if __name__=="__main__":main()
