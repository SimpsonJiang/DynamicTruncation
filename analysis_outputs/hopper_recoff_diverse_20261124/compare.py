"""Compare runs on identical data. Every source, reset and checkpoint has equal primary weight."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

OUT=Path(__file__).resolve().parent
METRICS=("total","position","velocity","touch","rootz","rooty","joints")


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def write(name,records):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)


def mean_by_count(records,k):
    return np.average([float(r[k]) for r in records],weights=[int(r["n"]) for r in records])


def main():
    manifest={r["run"]:r for r in read("checkpoints.csv")}
    episodes=read("episodes.csv")
    data=read("loss_by_episode.csv")
    sources=list(dict.fromkeys(r["source"] for r in episodes))
    keys={(r["run"],r["source"],r["reset_seed"],r["subset"]) for r in data}
    assert len(keys)==len(data)
    score_groups=defaultdict(list)
    by_episode=defaultdict(dict)
    for r in data:
        by_episode[r["run"],r["source"],r["reset_seed"]][r["subset"]]=r
        score_groups[r["run"],r["source"],r["subset"]].append(r)
        score_groups[r["run"],"All sources",r["subset"]].append(r)
    assert len(by_episode)==len(episodes)*len(manifest)
    for group in by_episode.values():
        base=group["all"]
        sub=[v for k,v in group.items() if k!="all"]
        assert sum(int(r["n"]) for r in sub)==int(base["n"])==500
        for k in METRICS:
            assert np.isclose(float(base[k]),mean_by_count(sub,k))
    records=[]
    for (run,source,subset),rs in score_groups.items():
        records.append(dict(**manifest[run],source=source,subset=subset,n=sum(int(r["n"]) for r in rs),
                            **{k:mean_by_count(rs,k) for k in METRICS}))
    write("per_checkpoint.csv",records)
    summary=[]
    for scope in ("all","exclude_all_producers","explicit_recoff"):
        for source in ["All sources",*sources]:
            for subset in ("all","zero","positive_small","high"):
                rs=[r for r in records if r["source"]==source and r["subset"]==subset
                    and (scope!="exclude_all_producers" or r["producer"]=="False")
                    and (scope!="explicit_recoff" or "_recoff_" in r["method"])]
                if not rs:continue
                assert len({r["n"] for r in rs})==1
                for metric in METRICS:
                    values={g:np.array([r[metric] for r in rs if r["group"]==g]) for g in ("low","middle","high")}
                    lo,hi=values["low"],values["high"]
                    if not len(lo) or not len(hi):continue
                    out=dict(scope=scope,source=source,subset=subset,metric=metric,n_obs=rs[0]["n"],
                             pair_win_rate=((hi[:,None]<lo).mean()+.5*(hi[:,None]==lo).mean()),
                             spearman=spearmanr([float(r["eval"]) for r in rs],[r[metric] for r in rs]).statistic)
                    for g,v in values.items():
                        out[g+"_n"]=len(v)
                        for label,n in (("q25",25),("median",50),("q75",75)):
                            out[g+"_"+label]=np.percentile(v,n)
                    summary.append(out)
    write("comparison.csv",summary)
    groups=defaultdict(list)
    run_source={(r["run"],r["source"]):r["total"] for r in records if r["subset"]=="all" and r["source"]!="All sources"}
    producers={ep["source"]:ep["run"] for ep in episodes}
    for r in records:
        if r["source"]=="All sources" and r["subset"]=="all":groups[r["method"],r["date"]].append(r)
    matched=[]
    for (method,date),rs in groups.items():
        lo=[r for r in rs if r["group"]=="low"];hi=[r for r in rs if r["group"]=="high"]
        if lo and hi:
            source_set=[s for s in sources if producers[s] not in {r["run"] for r in rs}]
            independent=lambda r:np.mean([run_source[r["run"],s] for s in source_set])
            matched.append(dict(method=method,date=date,low_seeds=",".join(r["seed"] for r in lo),
                                high_seeds=",".join(r["seed"] for r in hi),
                                low_median=np.median([r["total"] for r in lo]),high_median=np.median([r["total"] for r in hi]),
                                other_sources=len(source_set),other_source_low=np.median([independent(r) for r in lo]),
                                other_source_high=np.median([independent(r) for r in hi])))
    write("method_pairs.csv",matched)
    sensitivities=[]
    for name,scoring in [
        ("equal reward strata", {run:np.mean([next(r["total"] for r in records if r["run"]==run and r["source"]=="All sources" and r["subset"]==s)
                                             for s in ("zero","positive_small","high")]) for run in manifest}),
        *[(f"drop {dropped}",{run:np.mean([run_source[run,s] for s in sources if s!=dropped]) for run in manifest}) for dropped in sources],
        *[(f"drop reset {seed}",{run:np.mean([float(r["total"]) for r in score_groups[run,"All sources","all"]
                                              if r["reset_seed"]!=seed]) for run in manifest}) for seed in sorted({ep["reset_seed"] for ep in episodes})],
    ]:
        low=[v for k,v in scoring.items() if manifest[k]["group"]=="low"]
        high=[v for k,v in scoring.items() if manifest[k]["group"]=="high"]
        sensitivities.append(dict(test=name,low=np.median(low),high=np.median(high),
                                  high_to_low=np.median(high)/np.median(low)))
    write("sensitivity.csv",sensitivities)
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.8),layout="constrained",gridspec_kw={"width_ratios":[1,1.25]})
    colors={"low":"#a74132","middle":"#757c8a","high":"#0c766a"}
    for group,color in colors.items():
        vals=[r for r in records if r["group"]==group and r["subset"]=="all" and r["source"]=="All sources"]
        label={"low":"Eval <1","middle":"Eval 1 to <50","high":"Eval ≥50"}[group]
        left.scatter([float(r["eval"]) for r in vals],[r["total"] for r in vals],c=color,s=29,alpha=.82,label=f"{label} (n={len(vals)})")
    left.set(xlabel="Final evaluation return",ylabel="Reconstruction loss on all observations",xscale="symlog",
             xlim=(-.12,300),title="One point per checkpoint")
    left.set_xticks([0,1,10,100,250],labels=["0","1","10","100","250"]);left.legend(frameon=False,fontsize=9)
    scores=[next(r for r in summary if r["scope"]=="all" and r["source"]==s and r["subset"]=="all" and r["metric"]=="total") for s in sources]
    y=np.arange(len(sources))
    for i,g in enumerate(("low","high")):
        med=np.array([r[g+"_median"] for r in scores]);bounds=np.array([[r[g+"_q25"],r[g+"_q75"]] for r in scores])
        right.errorbar(med,y+(i-.5)*.23,xerr=[med-bounds[:,0],bounds[:,1]-med],fmt="o",capsize=3,
                       color=colors[g],label="Eval <1" if g=="low" else "Eval ≥50")
    right.set(yticks=y,yticklabels=sources,xlabel="Reconstruction loss · median and middle 50%",title="Same trajectories in both groups")
    right.invert_yaxis();right.legend(frameon=False)
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.18);ax.set_axisbelow(True)
    fig.savefig(OUT/"loss_comparison.png",dpi=165)


if __name__=="__main__":
    main()
