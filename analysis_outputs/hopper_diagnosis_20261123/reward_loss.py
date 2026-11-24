"""Inspect logged replay reward loss and score frozen models with the training loss.

Run from the repository root using PYTHONPATH=. and the project's Python.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from probe import N, OUT, load_policy, rollout


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def log_snapshot():
    windows = []
    for path in sorted(Path("logdir").glob("*eps0.05*/*hopper_hop_proprio*_1122/metrics.jsonl")):
        rows = [json.loads(s) for s in path.read_bytes().splitlines(keepends=True) if s.endswith(b"\n")]
        losses = [(r["step"], r["train/loss/rew"]) for r in rows if "train/loss/rew" in r]
        evals = [r["episode/eval_score"] for r in rows if "episode/eval_score" in r]
        for lo, hi in [(0, 100000), (100000, 200000), (200000, 300000), (300000, 400000), (400000, 510001)]:
            block = [(s, v) for s, v in losses if lo <= s < hi]
            if not block:
                continue
            steps, values = zip(*block)
            windows.append(dict(run=str(path.parent), start=lo, end_exclusive=hi, n=len(values),
                                last_logged_loss_step=steps[-1], mean=np.mean(values), median=np.median(values),
                                last=values[-1], max=max(values), exact_zero=sum(v==0 for v in values),
                                final_eval=evals[-1] if evals else None))
    write_csv("reward_loss_windows.csv", windows)


def score(agent, history):
    # A full posterior sequence from reset, with observations and incoming actions
    # aligned just as in replay. This is a diagnostic batch, not the original replay.
    torch.manual_seed(12345)
    initial = agent.get_initial_state(N)
    stoch, deter = initial["stoch"], initial["deter"]
    result = []
    for obs, incoming, reward in history:
        embed = agent.encoder(obs)
        incoming = initial["prev_action"] if incoming is None else incoming
        stoch, deter, _ = agent.rssm.obs_step(stoch, deter, incoming, embed, obs["is_first"])
        if reward is None:
            continue
        dist = agent.reward(agent.rssm.get_feat(stoch, deter))
        y = torch.as_tensor(reward, dtype=torch.float32)
        loss = -dist.log_prob(y[:, None])
        # Independent label construction using sorted bins, also checks entropy floor.
        bins = dist.bins
        assert bins.numel() == 255 and bins[127] == 0 and (bins[1:] > bins[:-1]).all()
        hi = torch.searchsorted(bins, y, right=True)
        lo = hi - 1
        weight = (y-bins[lo]) / (bins[hi]-bins[lo])
        target = torch.zeros_like(dist.logits)
        target.scatter_(1, lo[:, None], (1-weight)[:, None])
        target.scatter_(1, hi[:, None], weight[:, None])
        torch.testing.assert_close(loss, -(target * dist.logits.log_softmax(-1)).sum(-1), atol=8e-6, rtol=1e-5)
        h = -torch.special.xlogy(target, target).sum(-1)
        grad = (dist.probs-target).norm(dim=-1)  # per-step dCE/dlogits, before batch averaging
        result.append(torch.stack((y, loss, h, dist.probs[:, 127], dist.mode()[:, 0], grad), -1).numpy())
    return np.stack(result).astype("float64")


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    log_snapshot()
    models = {}
    for mode, seed in [("positive_only", 1), ("positive_only", 42), ("off", 42)]:
        run = Path(f"logdir/CC_eps0.05_recoff_wasser_symlog_adv{mode}_f64_H15/dmc_hopper_hop_proprio_s{seed}_1122")
        models[f"{mode}_s{seed}"] = load_policy(run)
    rows = []
    for source, (behavior, cfg) in models.items():
        for sampled in (False, True):
            history = []
            episodes = list(rollout(behavior, cfg, sampled, history))
            for label, (agent, _) in models.items():
                data = score(agent, history)
                np.testing.assert_allclose(data[:, :, 0].sum(axis=0), [ep["score"] for ep in episodes], atol=1e-4)
                y, ce, h, p0, pred, grad = data.reshape(-1, 6).T
                masks = {"zero": y==0, "small_positive": (y>0)&(y<0.1), "positive_ge_0.1": y>=0.1}
                assert np.all(sum(m.astype(int) for m in masks.values()) == 1)
                assert (ce >= h - 1e-5).all()
                total = float(ce.sum())
                for group, mask in {"all": np.ones(len(y), bool), **masks}.items():
                    row = dict(source=source, actions="sample" if sampled else "mode", model=label, group=group,
                               n=int(mask.sum()), frequency=mask.mean(), total_loss_share=ce[mask].sum()/total)
                    for key, values in (("ce", ce), ("target_entropy", h), ("excess_ce", ce-h), ("zero_bin_prob", p0),
                                        ("actual_reward", y), ("pred_reward", pred), ("logit_grad_l2", grad)):
                        row[key] = values[mask].mean() if mask.any() else None
                    rows.append(row)
            print(source, "sample" if sampled else "mode", "scored", flush=True)
    write_csv("reward_loss_breakdown.csv", rows)


if __name__ == "__main__":
    main()
