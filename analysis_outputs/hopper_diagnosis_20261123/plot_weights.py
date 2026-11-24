"""Plot parameter separation and held-fixed trajectory readouts from the weight audit."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent


def read(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    scan = {r["run"]:r["group"] for r in read("weight_scan.csv")}
    bins = read("weight_bins.csv")
    activities = read("weight_margin_cohort.csv")
    assert set(scan) == set(r["run"] for r in activities)
    fig,(left,right) = plt.subplots(1,2,figsize=(11.3,4.2),layout="constrained")
    for group,color,label in [("low","#a2392c","Eval <1"),("middle","#657188","1 ≤ eval <50"),("high","#14736d","Eval ≥50")]:
        bucket = [[r for r in bins if scan[r["run"]]==group and int(r["bin"])==i] for i in range(127,135)]
        x = [float(rows[0]["reward"]) for rows in bucket]
        low,med,hi = np.array([np.percentile([float(r["norm_relative_to_unused"]) for r in rows],
                                             [25,50,75]) for rows in bucket]).T
        left.fill_between(x,low,hi,color=color,alpha=.13)
        left.plot(x,med,".-",color=color,label=f"{label} (n={len(bucket[0])})")
        rows = [r for r in activities if r["group"]==group]
        right.scatter([float(r["score"]) for r in rows],[float(r["margin"]) for r in rows],
                      s=22,color=color,alpha=.77)
    left.set(xlabel="Reward bin value",ylabel="L2 distance from an unused output row",
             title="Output weights by final evaluation")
    left.legend(frameon=False)
    right.axhline(0,color="#505050",lw=1,ls="--")
    right.set(xlabel="Final evaluation return",ylabel="Zero logit minus target-weighted logit",
              title="Same positive-reward steps for every model",xscale="symlog")
    right.set_xlim(-.08,285)
    right.set_xticks([0,1,10,100,250],labels=["0","1","10","100","250"])
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(color="#aaa",alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(OUT / "reward_weights.png",dpi=165)


if __name__ == "__main__":
    main()
