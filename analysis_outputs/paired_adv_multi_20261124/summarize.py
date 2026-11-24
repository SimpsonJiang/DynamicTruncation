"""Validate nine independent diagnostics and compare groups within each frozen task/seed."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 (select headless backend before pyplot import)

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "logdir/diagnostics/paired_adv_multi_20261124"
TASKS = ("finger_spin", "hopper_hop", "quadruped_run")
SEEDS = (1, 42, 100)
G = ("nonpositive", "positive", "top_positive")
PREFIX = (4, 8, 16)
LABELS = (*G, "high_minus_positive", "positive_minus_nonpositive")


def load(path):
    return json.loads(path.read_text())


def csv_out(name, rows):
    if rows:
        with (DATA / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def interval(samples):
    x = samples[np.isfinite(samples)]
    if len(x) < 9500:
        return None, None
    return tuple(float(v) for v in np.quantile(x, [0.025, 0.975]))


def verify(dest, sel, items):
    with (dest / "eligible.csv").open() as f:
        catalog = list(csv.DictReader(f))
    assert len(catalog) == sel["eligible"]
    pos = [float(r["adv"]) for r in catalog if float(r["adv"]) > 0]
    assert np.isclose(np.quantile(pos, 0.9), sel["cutoff90"])
    assert {int(r["id"]) for r in catalog if r["selected"] == "True"} == {r["id"] for r in items}
    assert len(items) == len({(r["episode"], r["source_step"]) for r in items}) == 3 * sel["n_per_group"]
    for group in G:
        assert Counter(f"{r['depth']}/{r['period']}" for r in items if r["group"] == group) == sel["quotas"]
    for r in items:
        assert r["identical_root"] == (r["A"]["root"] and r["B"]["root"])
        assert r["A"]["root"] == r["B"]["root"]
        for a in ("A", "B"):
            arm = r[a]
            assert (len(arm["rewards"]) == 16) == (arm["failure"] is None)
            assert all(np.isfinite(x) and -1e-7 <= x <= 2.000001 for x in arm["rewards"])
    if any(r["A"]["failure"] is None for r in items):
        assert load(dest / "null_control.json")["identical_root_rewards_and_final_state"]


def common_strata(items):
    by = defaultdict(lambda: defaultdict(list))
    for r in items:
        if min(len(r["A"]["rewards"]), len(r["B"]["rewards"])) == 16:
            by[r["depth"], r["period"]][r["group"]].append(sum(r["A"]["rewards"]) - sum(r["B"]["rewards"]))
    sums = np.zeros(3)
    n = 0
    for cell in by.values():
        w = min(len(cell[g]) for g in G)
        if w:
            n += w
            sums += w * np.array([np.mean(cell[g]) for g in G])
    return n, sums / n if n else [None] * 3


def main():
    summaries, contrasts, task_rows, coverage, sensitivity, individual = [], [], [], [], [], []
    pooled = {}
    for tidx, task in enumerate(TASKS):
        datasets = {}
        for seed in SEEDS:
            dest = DATA / f"{task}_s{seed}"
            out = load(dest / "outcome.json")
            guard = load(dest / "guard.json")
            assert (
                out["identity"] == guard["identity"]
                and out["identity"]["seed"] == seed
                and out["identity"]["task"] == task
            )
            sel = load(dest / "selection.json") if (dest / "selection.json").exists() else {}
            items = load(dest / "pairs.json") if (dest / "pairs.json").exists() else []
            rr = dict(
                task=task,
                seed=seed,
                status=out["status"],
                guard_ready=guard["ready"],
                guard_failure=guard["failure"],
                guard_rejects=guard["rejected_policy_steps"],
                guard_validation_policy_steps=guard["profile"].get("validation_policy_steps"),
                episodes=sel.get("source_episodes", 0),
                proposed=sel.get("proposed", 0),
                cut=sel.get("eligible", 0),
                source_policy_steps=sel.get("source_steps", 0),
                eligible_nonpositive=sel.get("available", {}).get("nonpositive", 0),
                eligible_positive=sel.get("available", {}).get("positive", 0),
                eligible_high=sel.get("available", {}).get("top_positive", 0),
                positive_P90=sel.get("cutoff90"),
                per_group=sel.get("n_per_group", 0),
                roots=0,
                complete_pairs=0,
            )
            if items:
                assert guard["ready"] and sel["identity"] == out["identity"]
                verify(dest, sel, items)
                rr["roots"] = sum(r["identical_root"] for r in items)
                rr["complete_pairs"] = sum(min(len(r["A"]["rewards"]), len(r["B"]["rewards"])) == 16 for r in items)
                assert rr["complete_pairs"] == out["full_pairs"]
                datasets[seed] = (sel, items)
                n, means = common_strata(items)
                sensitivity.append(
                    dict(
                        task=task,
                        seed=seed,
                        supported_per_group=n,
                        **dict(zip(G, means)),
                        high_minus_positive=means[2] - means[1] if n else None,
                        positive_minus_nonpositive=means[1] - means[0] if n else None,
                    )
                )
                for r in items:
                    individual.append(
                        dict(
                            task=task,
                            seed=seed,
                            id=r["id"],
                            episode=r["episode"],
                            source_step=r["source_step"],
                            period=r["period"],
                            depth=r["depth"],
                            adv=r["adv"],
                            group=r["group"],
                            root=r["identical_root"],
                            fail_A=(r["A"]["failure"] or {}).get("reason", ""),
                            fail_B=(r["B"]["failure"] or {}).get("reason", ""),
                            steps_A=len(r["A"]["rewards"]),
                            steps_B=len(r["B"]["rewards"]),
                            **{
                                f"G_{arm}_{k}": sum(r[arm]["rewards"][:k]) if len(r[arm]["rewards"]) >= k else None
                                for arm in ("A", "B")
                                for k in PREFIX
                            },
                        )
                    )
            coverage.append(rr)
        if not datasets:
            continue
        episodes = max(sel["source_episodes"] for sel, items in datasets.values())
        w = (
            np.random.default_rng(93001 + tidx)
            .multinomial(episodes, np.full(episodes, 1 / episodes), 10000)
            .astype(float)
        )
        for seed, (sel, items) in datasets.items():
            for k in PREFIX:
                for g in G:
                    tried = [r for r in items if r["group"] == g]
                    v = [r for r in tried if min(len(r["A"]["rewards"]), len(r["B"]["rewards"])) >= k]
                    a = np.asarray([sum(r["A"]["rewards"][:k]) for r in v])
                    b = np.asarray([sum(r["B"]["rewards"][:k]) for r in v])
                    e = np.asarray([r["episode"] for r in v], dtype=int)
                    d = a - b
                    den = w @ np.bincount(e, minlength=episodes)
                    num = w @ np.bincount(e, weights=d, minlength=episodes)
                    boot = np.divide(num, den, out=np.full(10000, np.nan), where=den > 0)
                    if len(set(e)) < 2:
                        boot[:] = np.nan
                    point = float(np.mean(d)) if v else None
                    lo, hi = interval(boot)
                    pooled[task, seed, k, g] = (point, boot)
                    summaries.append(
                        dict(
                            task=task,
                            seed=seed,
                            K=k,
                            group=g,
                            attempt=len(tried),
                            root=sum(r["identical_root"] for r in tried),
                            valid_A=sum(len(r["A"]["rewards"]) >= k for r in tried),
                            valid_B=sum(len(r["B"]["rewards"]) >= k for r in tried),
                            pairs=len(v),
                            episodes=len(set(e)),
                            mean_A=float(a.mean()) if v else None,
                            mean_B=float(b.mean()) if v else None,
                            delta=point,
                            ci_low=lo,
                            ci_high=hi,
                            wins=int(sum(d > 0)),
                            ties=int(sum(d == 0)),
                            losses=int(sum(d < 0)),
                            both_zero=int(sum((a == 0) & (b == 0))),
                            mean_adv=float(np.mean([r["adv"] for r in tried])),
                        )
                    )
                for label, x, y in ((LABELS[3], G[2], G[1]), (LABELS[4], G[1], G[0])):
                    px, bx = pooled[task, seed, k, x]
                    py, by = pooled[task, seed, k, y]
                    point = px - py if px is not None and py is not None else None
                    boot = bx - by
                    lo, hi = interval(boot)
                    pooled[task, seed, k, label] = (point, boot)
                    contrasts.append(
                        dict(task=task, seed=seed, K=k, comparison=label, delta=point, ci_low=lo, ci_high=hi)
                    )
        for k in PREFIX:
            seeds = [s for s in datasets if all(pooled[task, s, k, g][0] is not None for g in G)]
            if not seeds:
                continue
            for label in LABELS:
                values, boot = zip(*(pooled[task, s, k, label] for s in seeds))
                lo, hi = interval(np.mean(boot, axis=0))
                task_rows.append(
                    dict(
                        task=task,
                        K=k,
                        metric=label,
                        n_seeds=len(seeds),
                        seeds=",".join(map(str, seeds)),
                        mean=np.mean(values),
                        ci_low=lo,
                        ci_high=hi,
                        positive_seeds=sum(x > 0 for x in values),
                        minimum=min(values),
                        maximum=max(values),
                    )
                )
    csv_out("coverage.csv", coverage)
    csv_out("summary.csv", summaries)
    csv_out("contrasts.csv", contrasts)
    csv_out("task_means.csv", task_rows)
    csv_out("matched_survivors.csv", sensitivity)
    csv_out("paired_readout.csv", individual)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for task, ax in zip(TASKS, axes):
        ax.axhline(0, color="0.55", ls="--", lw=0.8)
        for j, g in enumerate(G):
            points = [
                r
                for r in summaries
                if r["task"] == task and r["K"] == 16 and r["group"] == g and r["delta"] is not None
            ]
            ax.scatter(
                [j + (SEEDS.index(r["seed"]) - 1) * 0.08 for r in points],
                [r["delta"] for r in points],
                color="#92a9af",
                s=20,
                marker="o",
            )
            mean = next((r for r in task_rows if r["task"] == task and r["K"] == 16 and r["metric"] == g), None)
            if mean:
                if mean["ci_low"] is not None:
                    ax.vlines(j, mean["ci_low"], mean["ci_high"], color="#075751")
                ax.scatter(j, mean["mean"], marker="D", color="#075751", s=32)
        ax.set_title(task.replace("_", " ").title())
        ax.set_xticks(range(3), ["Nonpositive", "Positive", "High"])
        ax.set_xlim(-0.4, 2.4)
    axes[0].set_ylabel("16-step paired return (A − B)")
    fig.suptitle("Frozen CC checkpoints · dots: seeds, diamonds: equal-seed means")
    fig.savefig(HERE / "paired_returns.png", dpi=180)
    print(
        "Verified",
        len(coverage),
        "checkpoints;",
        len(individual),
        "attempted pairs;",
        sum(r["complete_pairs"] for r in coverage),
        "complete",
    )


if __name__ == "__main__":
    main()
