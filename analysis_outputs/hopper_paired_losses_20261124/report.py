"""Summarize fresh paired measurements; use the previous rec outputs only in validate_previous."""
import csv
import importlib.util
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from score import OUT, INPUT, HASHES, KEYS, inputs, read

EXTRA=("reward_ce","reward_entropy","reward_excess","reward_mae")
ALL=("total",*KEYS,"rootz","rooty","joints",*EXTRA)


def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def aggregate():
    models,episodes,data=inputs()
    reward=data["reward"][1:].numpy()
    masks={"all":np.ones_like(reward,bool),"zero":reward==0,"positive_small":(reward>0)&(reward<1),"high":reward>=1}
    per_ep,associations=[],[]
    target_entropy=None
    for i,model in enumerate(models):
        with np.load(OUT/"steps"/f"{i:02d}.npz") as f:
            assert f["run"].item()==model["run"]
            values={k:f[k].astype(np.float64) for k in f.files if k!="run"}
        if target_entropy is None:
            target_entropy=values["reward_entropy"]
        np.testing.assert_array_equal(values["reward_entropy"],target_entropy)
        values["total"]=sum(values[k] for k in KEYS)
        values["reward_excess"]=values["reward_ce"]-values["reward_entropy"]
        for subset,m in masks.items():
            rec=values["total"][m]
            ce=values["reward_ce"][m]
            associations.append(dict(run=model["run"],group=model["group"],subset=subset,n=int(m.sum()),
                within_run_rec_reward_spearman=spearmanr(rec,ce).statistic))
        for j,ep in enumerate(episodes):
            for subset,m in masks.items():
                keep=m[:,j]
                if keep.any():
                    per_ep.append(dict(run=model["run"],source=ep["source"],reset_seed=ep["reset_seed"],
                                       subset=subset,n=int(keep.sum()),**{k:values[k][keep,j].mean() for k in ALL}))
    save("loss_by_episode.csv",per_ep)
    save("within_checkpoint_ranks.csv",associations)
    # Reuse the original source / reward strata / checkpoint inclusion and weighting.
    for name in ("episodes.csv","checkpoints.csv"):
        (OUT/name).write_bytes((INPUT/name).read_bytes())
    spec=importlib.util.spec_from_file_location("recoff_compare", INPUT/"compare.py")
    compare=importlib.util.module_from_spec(spec);spec.loader.exec_module(compare)
    compare.OUT=OUT
    compare.METRICS=tuple(k for k in ALL if k!="reward_entropy")
    compare.main()
    return per_ep, models


def validate_previous(per_ep):
    old=read(INPUT/"loss_by_episode.csv")
    key=lambda r:(r["run"],r["source"],str(r["reset_seed"]),r["subset"])
    by_key={key(r):r for r in old}
    assert len(by_key)==len(per_ep) and set(by_key)=={key(r) for r in per_ep}
    diffs=defaultdict(list)
    for r in per_ep:
        ref=by_key[key(r)]
        assert int(ref["n"])==r["n"]
        for k in ("total",*KEYS,"rootz","rooty","joints"):
            diffs[k].append(abs(float(ref[k])-r[k]))
    maxdiff={k:max(v) for k,v in diffs.items()}
    assert max(maxdiff.values())<1e-6,maxdiff
    (OUT/"validation.json").write_text(json.dumps(dict(input_sha256=HASHES,checkpoint_count=70,
                        paired_steps=70*16000,matched_episode_strata=len(per_ep),
                        max_abs_difference_from_previous_rec=maxdiff),indent=2))


def paired(models):
    rows=read(OUT/"per_checkpoint.csv")
    episodes=read(OUT/"episodes.csv")
    by_source={(r["run"],r["source"]):r for r in rows if r["subset"]=="all"}
    by_stratum={(r["run"],r["subset"]):r for r in rows if r["source"]=="All sources"}
    producers={r["source"]:r["run"] for r in episodes}
    rank, pairs=[],[]
    for scope in ("all","exclude_all_producers","explicit_recoff"):
        valid={r["run"] for r in models if (scope!="exclude_all_producers" or r["producer"]=="False")
               and (scope!="explicit_recoff" or "_recoff_" in r["method"])}
        for subset in ("all","zero","positive_small","high"):
            r=[v for v in rows if v["source"]=="All sources" and v["subset"]==subset and v["run"] in valid]
            lo=[x for x in r if x["group"]=="low"];hi=[x for x in r if x["group"]=="high"]
            count=defaultdict(int)
            for l in lo:
                for h in hi:
                    a=float(h["total"])-float(l["total"])
                    b=float(h["reward_ce"])-float(l["reward_ce"])
                    assert a!=0 and b!=0
                    count[("rec_lower" if a<0 else "rec_higher")+"_"+("reward_lower" if b<0 else "reward_higher")]+=1
            rank.append(dict(scope=scope,subset=subset,n=len(r),pairs=len(lo)*len(hi),
                             rec_reward_spearman=spearmanr([float(i["total"]) for i in r],
                                                            [float(i["reward_ce"]) for i in r]).statistic,
                             **{k:count[k] for k in ("rec_lower_reward_lower","rec_lower_reward_higher",
                                                    "rec_higher_reward_lower","rec_higher_reward_higher")}))
    save("joint_comparison.csv",rank)
    for rec in read(OUT/"method_pairs.csv"):
        rs=[r for r in rows if r["source"]=="All sources" and r["subset"]=="all" and
            r["method"]==rec["method"] and r["date"]==rec["date"]]
        allowed=[s for s,v in producers.items() if v not in {r["run"] for r in rs}]
        more={}
        for g in ("low","high"):
            chosen=[r for r in rs if r["group"]==g]
            more[g+"_reward"]=np.median([float(r["reward_ce"]) for r in chosen])
            more[g+"_other_source_reward"]=np.median([np.mean([float(by_source[r["run"],s]["reward_ce"]) for s in allowed]) for r in chosen])
        pairs.append(dict(**rec,**more))
    save("paired_method_checks.csv",pairs)
    eps=[r for r in read(OUT/"loss_by_episode.csv") if r["subset"]=="all"]
    by_run=defaultdict(list)
    for row in eps:by_run[row["run"]].append(row)
    sensitivity=[]
    for row in read(OUT/"sensitivity.csv"):
        test=row["test"]; obs={}
        for model in models:
            name=model["run"]
            if test=="equal reward strata":
                loss=np.mean([float(by_stratum[name,s]["reward_ce"]) for s in ("zero","positive_small","high")])
            elif test.startswith("drop reset "):
                loss=np.mean([float(r["reward_ce"]) for r in by_run[name] if r["reset_seed"]!=test.removeprefix("drop reset ")])
            else:
                loss=np.mean([float(by_source[name,s]["reward_ce"]) for s in producers if s!=test.removeprefix("drop ")])
            obs[name]=loss
        sensitivity.append(dict(**row, **{g+"_reward":np.median([obs[v["run"]] for v in models if v["group"]==g])
                                           for g in ("low","high")}))
    save("paired_sensitivity.csv",sensitivity)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    for ax,subset,title in zip(axes,("all","high"),("All real observations","Real decision reward ≥1")):
        for g,color in (("low","#ae4332"),("middle","#73808b"),("high","#087a6b")):
            rs=[v for v in rows if v["source"]=="All sources" and v["subset"]==subset and v["group"]==g]
            ax.scatter([float(r["total"]) for r in rs],[float(r["reward_ce"]) for r in rs],s=30,
                       color=color,alpha=.8,label={"low":"Eval <1 (12)","middle":"1 ≤ eval <50 (20)","high":"Eval ≥50 (38)"}[g])
        ax.set(title=title,xlabel="Mean observation reconstruction loss",ylabel="Mean reward cross-entropy (nats)")
        ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.2);ax.set_axisbelow(True)
    axes[0].legend(frameon=False,fontsize=9)
    fig.savefig(OUT/"paired_losses.png",dpi=165)


def observation_pairs(models):
    """First take medians across models on each identical frame; ties remain separate."""
    rec,ce=[],[]
    for i in range(len(models)):
        with np.load(OUT/"steps"/f"{i:02d}.npz") as z:
            rec.append(sum(z[k].astype(np.float64) for k in KEYS))
            ce.append(z["reward_ce"])
    with np.load(INPUT/"observations.npz") as z:
        y=z["reward"][1:]
    rows=[]
    for scope in ("all","exclude_all_producers"):
        def indices(g):
            return [i for i,r in enumerate(models) if r["group"]==g and (scope=="all" or r["producer"]=="False")]
        diffs=[np.median(np.asarray(v)[indices("high")],axis=0)-np.median(np.asarray(v)[indices("low")],axis=0)
               for v in (rec,ce)]
        for subset,mask in (("all",np.ones_like(y,bool)),("zero",y==0),("positive_small",(y>0)&(y<1)),("high",y>=1)):
            a,b=[d[mask] for d in diffs]
            rows.append(dict(scope=scope,subset=subset,n=len(a),rec_lower=int(sum(a<0)),rec_tied=int(sum(a==0)),
                             reward_lower=int(sum(b<0)),reward_tied=int(sum(b==0)),both_lower=int(sum((a<0)&(b<0)))))
    save("same_observation_counts.csv",rows)


if __name__=="__main__":
    ep,models=aggregate()
    paired(models)
    observation_pairs(models)
    validate_previous(ep)
