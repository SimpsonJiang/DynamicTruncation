"""Compare loss-dependent radii on identical held-reset retrieval folds."""

import argparse
import csv
import sys
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent
PREV = OUT.parent / "reward_bank_refs_20261126"
sys.path.insert(0, str(PREV))
from compare_refs import evaluate, inputs, write


def bank_loss_ranks(loss):
    """Map midranks to [0, 1]. The evaluator requires at least three references."""
    smaller = (loss[:, None] > loss[None, :]).sum(1)
    equal = (loss[:, None] == loss[None, :]).sum(1)
    return (smaller + 0.5 * (equal - 1)) / (len(loss) - 1)


def compare_checkpoint(index, model, episodes, data):
    rows = []

    def probe(fold, squared_distances, bank_indices, loss, target, seed, train):
        held = seed == fold
        calibration_negatives = (seed == (fold + 1) % 4) & ~target
        severe = target & (loss > loss[train].quantile(0.99))
        ranks = bank_loss_ranks(loss[bank_indices])
        for scale_ratio in (1.0, 1.25, 1.5, 2.0):
            multipliers = scale_ratio ** (ranks - 0.5)
            effective = squared_distances / multipliers.square()
            distance = effective.topk(3, largest=False).values.mean(1).sqrt()
            radius = distance[calibration_negatives].quantile(0.05)
            hit = held & (distance <= radius)
            tp = hit & target
            rows.append(dict(
                run=model["run"], fold=fold, c=scale_ratio, n=int(held.sum()),
                targets=int((held & target).sum()), hits=int(hit.sum()), tp=int(tp.sum()),
                severe=int((held & severe).sum()), severe_tp=int((hit & severe).sum()),
                target_loss=float(loss[held & target].double().sum()),
                retrieved_loss=float(loss[tp].double().sum()), radius=float(radius),
            ))

    evaluate(index, model, episodes, data, radius_probe=probe)
    with (PREV / f"model_{index:02d}.csv").open() as file:
        baseline = [r for r in csv.DictReader(file) if r["rule"] == "q95_under" and r["key"] == "curr4"]
    for old, new in zip(baseline, (r for r in rows if r["c"] == 1), strict=True):
        for old_key, new_key in (("fold", "fold"), ("tp", "tp"), ("target", "targets"), ("hits", "hits")):
            assert int(old[old_key]) == new[new_key]
    write(OUT / f"folds_{index:02d}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=range(3), type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    models, episodes, data = inputs()
    cohort = [r for r in models if "_eps0.05_recoff_" in r["method"] and r["run"].endswith("_1122")]
    assert len(cohort) == 12
    for i, model in enumerate(cohort):
        if i % 3 == args.part:
            compare_checkpoint(i, model, episodes, data)
