"""Summarize matched rollouts. Resample source episodes jointly across groups."""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment import GROUPS, OUT, PREFIXES, K, N, csv_rows, save_json


def inspect_results():
    selection = json.loads((OUT / "selected.json").read_text())
    guard = json.loads((OUT / "guard.json").read_text())
    results = json.loads((OUT / "pairs.json").read_text())
    with (OUT / "eligible.csv").open() as f:
        catalog = list(csv.DictReader(f))
    assert len(catalog) == selection["eligible"] and len(results) == 3 * N
    assert {int(r["id"]) for r in catalog if r["selected"] == "True"} == {r["id"] for r in results}
    assert len({(r["episode"], r["source_step"]) for r in results}) == len(results)
    q = np.quantile([float(r["adv"]) for r in catalog if float(r["adv"]) > 0], 0.9)
    assert np.isclose(q, selection["cutoff90"]) and selection["identity"] == guard["identity"]
    for g in GROUPS:
        subset = [r for r in results if r["group"] == g]
        assert len(subset) == N
        assert Counter(r["depth"] for r in subset) == {
            int(d): n for d, n in selection["selected_depth_counts_per_group"].items()
        }
    for r in results:
        assert r["identical_root"] == (r["A"]["root"] and r["B"]["root"])
        for a in ("A", "B"):
            w = r[a]["rewards"]
            assert all(v in (0.0, 1.0, 2.0) for v in w)
            assert (len(w) == K) == (r[a]["failure"] is None)
    return selection, guard, results


def main():
    selection, guard, results = inspect_results()
    rng = np.random.default_rng(93001)
    episodes = selection["source_episodes"]
    counts = rng.multinomial(episodes, np.full(episodes, 1 / episodes), size=10000)
    rows, contrasts, distributions, complete, source_mix = [], [], {}, [], []
    for g in GROUPS:
        group = [r for r in results if r["group"] == g]
        for label, subset in (
            ("all", group),
            ("reset", [r for r in group if r["source_step"] == 0]),
            ("after_reset", [r for r in group if r["source_step"] > 0]),
        ):
            valid = [r for r in subset if min(len(r["A"]["rewards"]), len(r["B"]["rewards"])) >= K]
            deltas = [sum(r["A"]["rewards"]) - sum(r["B"]["rewards"]) for r in valid]
            source_mix.append(
                dict(
                    group=g,
                    origin=label,
                    attempted=len(subset),
                    paired=len(valid),
                    median_source_step=float(np.median([r["source_step"] for r in subset])) if subset else None,
                    median_adv=float(np.median([r["adv"] for r in subset])) if subset else None,
                    mean_delta_16=float(np.mean(deltas)) if deltas else None,
                )
            )
        for k in PREFIXES:
            valid = [r for r in group if min(len(r["A"]["rewards"]), len(r["B"]["rewards"])) >= k]
            a = np.array([sum(r["A"]["rewards"][:k]) for r in valid])
            b = np.array([sum(r["B"]["rewards"][:k]) for r in valid])
            d = a - b
            e = np.array([r["episode"] for r in valid], dtype=int)
            denom = counts @ np.bincount(e, minlength=episodes)
            numer = counts @ np.bincount(e, weights=d, minlength=episodes)
            means = np.divide(numer, denom, out=np.full(denom.shape, np.nan), where=denom > 0)
            distributions[g, k] = means
            interval = np.nanquantile(means, [0.025, 0.975]) if valid else (None, None)
            row = dict(
                group=g,
                K=k,
                attempted=len(group),
                roots=sum(r["identical_root"] for r in group),
                reached_A=sum(len(r["A"]["rewards"]) >= k for r in group),
                reached_B=sum(len(r["B"]["rewards"]) >= k for r in group),
                paired=len(valid),
                source_episodes=len(set(e)),
                mean_A=float(a.mean()) if valid else None,
                mean_B=float(b.mean()) if valid else None,
                delta=float(d.mean()) if valid else None,
                ci_low=interval[0],
                ci_high=interval[1],
                wins=int(sum(d > 0)),
                ties=int(sum(d == 0)),
                losses=int(sum(d < 0)),
                both_zero=int(sum((a == 0) & (b == 0))),
            )
            rows.append(row)
            if k == K:
                for r in group:
                    a_rewards, b_rewards = r["A"]["rewards"], r["B"]["rewards"]
                    complete.append(
                        dict(
                            id=r["id"],
                            group=g,
                            episode=r["episode"],
                            depth=r["depth"],
                            adv=r["adv"],
                            source_step=r["source_step"],
                            root=r["identical_root"],
                            steps_A=len(a_rewards),
                            steps_B=len(b_rewards),
                            failure_A=(r["A"]["failure"] or {}).get("reason", ""),
                            failure_B=(r["B"]["failure"] or {}).get("reason", ""),
                            **{
                                f"G_{arm}_{h}": sum(rew[:h]) if len(rew) >= h else ""
                                for arm, rew in (("A", a_rewards), ("B", b_rewards))
                                for h in PREFIXES
                            },
                            **{
                                f"delta_{h}": (
                                    sum(a_rewards[:h]) - sum(b_rewards[:h])
                                    if min(len(a_rewards), len(b_rewards)) >= h
                                    else ""
                                )
                                for h in PREFIXES
                            },
                        )
                    )
    for k in PREFIXES:
        for x, y in ((GROUPS[2], GROUPS[1]), (GROUPS[1], GROUPS[0])):
            dx, dy = [next(r["delta"] for r in rows if r["group"] == g and r["K"] == k) for g in (x, y)]
            dist = distributions[x, k] - distributions[y, k]
            interval = np.nanquantile(dist, [0.025, 0.975]) if np.isfinite(dist).any() else (None, None)
            contrasts.append(
                dict(
                    K=k,
                    comparison=x + " minus " + y,
                    mean=dx - dy if dx is not None and dy is not None else None,
                    ci_low=interval[0],
                    ci_high=interval[1],
                )
            )
    csv_rows("summary.csv", rows)
    csv_rows("contrasts.csv", contrasts)
    csv_rows("source_mix.csv", source_mix)
    csv_rows("paired_readout.csv", complete)
    save_json("stats.json", dict(summary=rows, contrasts=contrasts, bootstrap_draws=10000, bootstrap_seed=93001))
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    for offset, g, label, color in zip(
        (-0.43, 0, 0.43),
        GROUPS,
        ("Nonpositive", "Ordinary positive", "Top 10% of positive"),
        ("#596073", "#277d74", "#b05818"),
    ):
        valid = [r for r in rows if r["group"] == g and r["delta"] is not None]
        ax.plot([r["K"] + offset for r in valid], [r["delta"] for r in valid], "o", color=color, label=label)
        for r in valid:
            ax.vlines(r["K"] + offset, r["ci_low"], r["ci_high"], color=color)
    ax.axhline(0, color="black", lw=0.8, linestyle="--")
    ax.set_xticks(PREFIXES)
    ax.set_xlabel("Real policy steps after restore")
    ax.set_ylabel("Mean paired return difference (A − B)")
    ax.set_title("Finger Spin proprio · frozen CC seed 1")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(Path(__file__).with_name("paired_returns.png"), dpi=180)
    print(json.dumps(dict(summary=rows, contrasts=contrasts), indent=1))


if __name__ == "__main__":
    main()
