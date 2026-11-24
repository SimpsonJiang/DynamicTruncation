"""Aggregate fixed-input comparisons by run; never pool the two gait sources."""
import csv
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent


def main():
    with (OUT/"common_trajectory_reconstruction.csv").open() as f:
        data=list(csv.DictReader(f))
    with (OUT/"training_windows.csv").open() as f:
        runs={r["run"] for r in csv.DictReader(f)}
    groups={"low":lambda y:y<1,"other":lambda y:y>=1,"middle":lambda y:1<=y<50,"high":lambda y:y>=50}
    keys=("total_loss","position_loss","velocity_loss","touch_loss","height_mae","speed_mae","true_h","decoded_h",
          "true_speed","decoded_speed","true_stand","decoded_stand","reward_head","decoded_substep_proxy")
    summary=[]
    for source in ("cc_good","cq_good"):
        for subset in ("high_ge_1","positive_ge_0.1","whole_episode_return_ge_100","all","zero"):
            rows=[r for r in data if r["source"]==source and r["subset"]==subset]
            assert len(rows)==len(runs) and {r["run"] for r in rows}==runs
            assert len({r["n"] for r in rows})==len({r["episodes"] for r in rows})==1
            assert len({r["true_h"] for r in rows})==len({r["true_speed"] for r in rows})==1
            for group,filt in groups.items():
                g=[r for r in rows if filt(float(r["final_eval"]))]
                result=dict(source=source,subset=subset,group=group,runs=len(g),steps_per_run=g[0]["n"],
                            episodes=g[0]["episodes"],fewer_than_half_standing=sum(float(r["decoded_stand"])<.5 for r in g))
                for k in keys:
                    vals=[float(r[k]) for r in g]
                    assert np.isfinite(vals).all()
                    for label,value in zip(("q25","median","q75"),np.percentile(vals,[25,50,75])):
                        result[k+"_"+label]=value
                summary.append(result)
                if subset in ("high_ge_1","whole_episode_return_ge_100"):
                    print(source,subset,group,len(g),"n",g[0]["n"],
                          *[f"{k}={result[k+'_median']:.3f}" for k in
                            ("total_loss","position_loss","velocity_loss","touch_loss","decoded_h",
                             "decoded_speed","decoded_stand","height_mae")],"below half",result["fewer_than_half_standing"])
    with (OUT/"cohort_summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)


if __name__=="__main__":
    main()
