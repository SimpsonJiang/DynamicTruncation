"""Validate paired numerators and denominators before pooling the 12 models."""
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = {"knn_fixed", "knn_loss", "kde_fixed_1", "kde_top3_geometry_1",
           *(f"kde_{variant}_{width}" for variant in ("loss", "top3_loss") for width in ("0.5", "1", "2"))}
COUNTS = ["n", "hits", "targets", "tp", "severe", "severe_tp"]
MASK = ["lost", "lost_severe", "lost_hit", "rescued", "rescued_severe", "rescued_hit", "extra_neg"]


def read(p):
    with p.open() as stream:
        return list(csv.DictReader(stream))


def write(p, rows):
    with p.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, group, stage):
    counts = COUNTS + (MASK if stage == "tail" else [])
    data = defaultdict(lambda: defaultdict(float))
    for r in rows:
        for key in counts:
            data[tuple(r[k] for k in group)][key] += float(r[key])
    result = []
    for group_values, c in sorted(data.items()):
        out = dict(zip(group, group_values, strict=True))
        out.update(c)
        out.update(recall=c["tp"]/c["targets"], severe_recall=c["severe_tp"]/c["severe"],
                   precision=c["tp"]/c["hits"], fpr=(c["hits"]-c["tp"])/(c["n"]-c["targets"]))
        if stage == "tail":
            out.update(rescue_rate=c["rescued"]/c["lost"] if c["lost"] else "",
                       severe_rescue_rate=c["rescued_severe"]/c["lost_severe"] if c["lost_severe"] else "",
                       added_precision=c["rescued"]/(c["rescued"]+c["extra_neg"]) if c["rescued"]+c["extra_neg"] else "",
                       hit_rescue_rate=c["rescued_hit"]/c["lost_hit"] if c["lost_hit"] else "")
        result.append(out)
    return result


def summarize(stage):
    all_rows = []
    for idx in range(12):
        rows = read(ROOT/f"{stage}_{idx:02d}.csv")
        folds = range(4)
        depths = range(8, 15) if stage == "tail" else [-1]
        grouped = defaultdict(list)
        for r in rows:
            grouped[int(r["fold"]), int(r.get("depth", -1))].append(r)
        assert set(grouped) == set(itertools.product(folds, depths))
        for group in grouped.values():
            assert len(group) == len(METHODS) and {r["method"] for r in group} == METHODS
            same = ("run","h","n","targets","severe") + (("lost","lost_severe") if stage == "tail" else ())
            assert all(len({r[k] for r in group}) == 1 for k in same)
            for r in group:
                assert 0 <= int(r["severe_tp"]) <= min(int(r["tp"]),int(r["severe"]))
                assert int(r["tp"]) <= min(int(r["hits"]),int(r["targets"]))
                if stage == "tail":
                    assert 0 <= float(r["rescued_hit"]) <= float(r["lost_hit"]) + 1e-5
                    assert float(r["rescued_severe"]) <= float(r["rescued"]) + 1e-5
        all_rows.extend(rows)
    overall = aggregate(all_rows, ["method"], stage)
    for r in overall:
        assert r["n"] == (38400 if stage == "short" else 263424)
        assert all(math.isfinite(r[k]) for k in COUNTS)
    write(ROOT/f"{stage}_overall.csv",overall)
    models = {r["run"]: r for r in read(ROOT.parent/"hopper_recoff_diverse_20261124"/"checkpoints.csv")}
    per_model = aggregate(all_rows, ["run","method"], stage)
    for r in per_model:
        r.update(seed=models[r["run"]]["seed"], final_eval=models[r["run"]]["eval"])
    write(ROOT/f"{stage}_by_checkpoint.csv", per_model)
    if stage == "tail":
        write(ROOT/"tail_by_depth.csv",aggregate(all_rows,["depth","method"],stage))
    return overall


if __name__ == "__main__":
    for stage in ("short","tail"):
        for r in summarize(stage):
            if r["method"] in ("knn_fixed","knn_loss","kde_top3_loss_1","kde_top3_geometry_1","kde_loss_1"):
                print(stage, r["method"], {k: round(r[k],3) for k in ("tp","severe_tp","precision","fpr", *(
                    ("rescued","lost","rescued_severe","lost_severe","extra_neg") if stage=="tail" else ()))})
