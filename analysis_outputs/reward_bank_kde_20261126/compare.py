"""Paired held-reset reward-bank matchers on recorded Hopper actions and frozen models."""
import argparse
import csv
import itertools
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "reward_bank_radius_20261126"))
from pilot import bank_loss_ranks, inputs, write
from compare_refs import KEYS, load_policy
from truncation import advantage_truncation_score, build_truncation_mask, cal_ens_uncertainty


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def make_banks(keys, loss, error, reset):
    """Reproduce the original reference IDs, including interleaved skipped draws."""
    episode = torch.arange(32).repeat(100)
    gen = torch.Generator().manual_seed(37)
    banks = []
    for fold in range(4):
        train = (reset[episode] != fold) & (reset[episode] != (fold + 1) % 4)
        low, high = torch.quantile(loss[train], torch.tensor([0.95, 0.99]))
        valid = train & (loss > low) & (error > 0)
        for skipped in (None, *range(8)):
            selected = valid if skipped is None else valid & (episode // 4 != skipped)
            ids = []
            for e in range(32):
                candidates = (selected & (episode == e)).nonzero().flatten()
                ids.extend(candidates[torch.randperm(len(candidates), generator=gen)[:8]].tolist())
            if skipped is None:
                assert len(ids) >= 3
                z = keys[ids]
                sq = (2 - 2 * (z @ z.T)).clamp_min(0)
                sq.fill_diagonal_(torch.inf)
                # Median distance to a bank point's third nearest OTHER bank point.
                kth = min(len(ids) - 1, 3)
                bandwidth = sq.kthvalue(kth).values.sqrt().quantile(0.5)
                assert torch.isfinite(bandwidth) and bandwidth > 0
                scales = 1.25 ** (bank_loss_ranks(loss[ids]) - 0.5)
                banks.append((z, scales, bandwidth, low, high))
    return banks


def match_scores(query, bank):
    keys, scales, bandwidth, _, _ = bank
    sq = (2 - 2 * (query @ keys.T)).clamp_min(0)
    for kind, effective in (("fixed", sq), ("loss", sq / scales.square())):
        nearest = effective.topk(3, largest=False).values
        yield f"knn_{kind}", -nearest.mean(-1).sqrt()
        for multiplier in (0.5, 1.0, 2.0) if kind == "loss" else (1.0,):
            log_kernels = -effective / (2 * (bandwidth * multiplier).square())
            score = log_kernels.logsumexp(-1) - math.log(len(keys))
            yield f"kde_{kind}_{multiplier:g}", score
            if kind == "loss":
                mass = -nearest / (2 * (bandwidth * multiplier).square())
                yield f"kde_top3_loss_{multiplier:g}", mass.logsumexp(-1) - math.log(3)
        if kind == "loss":
            # Explicit sensitivity: first pick geometric neighbours, then apply their individual bandwidths.
            ids = sq.topk(3, largest=False).indices
            raw_first = effective.gather(-1, ids)
            yield "kde_top3_geometry_1", (-raw_first / (2 * bandwidth.square())).logsumexp(-1) - math.log(3)


def counts(hit, target, severe):
    return dict(n=hit.numel(), targets=int(target.sum()), severe=int(severe.sum()), hits=int(hit.sum()),
                tp=int((hit & target).sum()), severe_tp=int((hit & severe).sum()))


def short_prior(agent, stoch, deter, starts, actions):
    rssm = agent.rssm
    s, d = stoch[starts].flatten(0, 1), deter[starts].flatten(0, 1)
    torch.manual_seed(182)
    for j in range(1, 5):
        action = actions[starts + j].flatten(0, 1)
        steps = [rssm.img_step(x, y, z) for x, y, z in zip(s.split(64), d.split(64), action.split(64))]
        s, d = (torch.cat(parts) for parts in zip(*steps))
    return F.normalize(d)


def gate_scores(agent, feat):
    heads = [head(feat) for head in agent.value]
    raw = cal_ens_uncertainty(heads, None, "wasser", distance_space=agent.distance_space)
    if agent.adv_scale is None:
        return raw.squeeze(-1)[None]
    values = torch.stack([head.mode() for head in heads])
    reward = agent._frozen_reward(feat).mode()
    cont = agent._frozen_cont(feat).mean
    pairs = [(0, 1)] if agent.mixed_value_ensemble else itertools.combinations(range(len(heads)), 2)
    scores = []
    for i, j in pairs:
        value = (values[i] + values[j]) / 2
        returns = agent._lambda_return(torch.zeros_like(cont), 1-cont, reward, value, value, 1-1/agent.horizon, agent.lamb)
        adv = (returns - value[:, :-1]) / agent.adv_scale.value.clamp_min(agent.adv_scale.eps)
        g = advantage_truncation_score(raw, adv, mode=agent.adv_trunc_mode, max_factor=agent.adv_trunc_max_factor)
        scores.append(g.squeeze(-1))
    return torch.stack(scores)


def measure_short(model, index, short, reset, loss, error, banks):
    rows = []
    for fold, bank in enumerate(banks):
        _, _, bandwidth, low, high = bank
        goal = (loss > low) & (error > 0)
        extreme = goal & (loss > high)
        cal = (reset == (fold + 1) % 4) & ~goal
        held = reset == fold
        for name, score in match_scores(short, bank):
            hit = score[held] >= score[cal].quantile(0.95)
            rows.append(dict(run=model["run"], fold=fold, method=name, h=float(bandwidth),
                             **counts(hit, goal[held], extreme[held])))
    previous = read(OUT.parent / "reward_bank_radius_20261126" / f"folds_{index:02d}.csv")
    for row in rows:
        if row["method"] not in ("knn_fixed","knn_loss"):
            continue
        c = 1.0 if row["method"] == "knn_fixed" else 1.25
        old = next(r for r in previous if int(r["fold"]) == row["fold"] and float(r["c"]) == c)
        for field in ("n","targets","tp","hits","severe","severe_tp"):
            assert row[field] == int(old[field]), (index, row["fold"], row["method"], field, row[field], old[field])
    write(OUT / f"short_{index:02d}.csv", rows)


def score_tail(model, index, agent, stoch, deter, obs_loss, error, reset, banks, actions):
    """Replay the current prefix rule with each matcher's threshold fitted on real calibration negatives."""
    frame = torch.arange(4, 500, 5)
    real = F.normalize(deter[frame].flatten(0, 1))
    cal_loss = obs_loss[frame].flatten()
    cal_error = error[frame].flatten()
    frame_reset = reset.repeat(len(frame))
    starts = torch.arange(0, 486, 5)
    imagined, gates = [], []
    torch.manual_seed(182)
    for t in starts:
        s, d = stoch[t], deter[t]
        trajectory = [agent.rssm.get_feat(s, d)]
        for j in range(1, 16):
            s, d = agent.rssm.img_step(s, d, actions[t + j])
            trajectory.append(agent.rssm.get_feat(s, d))
        feat = torch.stack(trajectory, 1)
        imagined.append(F.normalize(feat[:, 1:, -d.shape[-1]:], dim=-1))
        gates.append(gate_scores(agent, feat))
    queries = torch.cat(imagined)
    scores = torch.cat(gates, 1)
    assert torch.isfinite(queries).all() and torch.isfinite(scores).all()
    kappa = agent.trunc_kappa.value
    def mask(x):
        return build_truncation_mask(x.reshape(-1, 15, 1), kappa, 8).reshape_as(x)
    base = mask(scores)
    assert base[:, :, :8].all()
    legacy = read(OUT.parent / "prior8_14_threat_20261125" / f"run_{index:02d}.csv")
    for ref in legacy:
        j = int(ref["depth"])
        assert abs(float((~base[:, :, j]).sum()) / len(scores) - float(ref["all_positions_lost"])) < 1e-5
    episode = torch.arange(32).repeat(len(starts))
    time = starts.repeat_interleave(32)[:, None] + torch.arange(1, 16)
    loss_query = obs_loss[time, episode[:, None]]
    err_query = error[time, episode[:, None]]
    rows = []
    for fold, bank in enumerate(banks):
        _, _, bandwidth, low, high = bank
        real_goal = (cal_loss > low) & (cal_error > 0)
        cal = (frame_reset == (fold + 1) % 4) & ~real_goal
        held = reset[episode] == fold
        goal = (loss_query[held] > low) & (err_query[held] > 0)
        severe = goal & (loss_query[held] > high)
        old = base[:, held]
        # Compare the same denominator and the same critic draws across matchers.
        def expected(x):
            return float(x.sum()) / len(scores)
        for (name, calibration), (check, query) in zip(match_scores(real[cal], bank),
                                                        match_scores(queries[held], bank), strict=True):
            assert check == name
            threshold = calibration.quantile(0.95)
            hit = query >= threshold
            pos = torch.arange(15)
            last_hit = torch.where(hit, pos, -1).amax(1, keepdim=True)
            adjusted = torch.where(pos <= last_hit, scores[:, held] / 1.25, scores[:, held])
            kept = mask(adjusted)
            assert (kept | ~old).all()
            added = kept & ~old
            for j in range(8, 15):
                new = added[:, :, j]
                y, peak = goal[:, j], severe[:, j]
                rows.append(dict(run=model["run"], fold=fold, depth=j, method=name, h=float(bandwidth),
                                 threshold=float(threshold), **counts(hit[:, j], y, peak),
                                 lost=expected(~old[:, :, j] & y), lost_severe=expected(~old[:, :, j] & peak),
                                 rescued=expected(new & y), rescued_severe=expected(new & peak),
                                 lost_hit=expected(~old[:, :, j] & y & hit[:, j]),
                                 rescued_hit=expected(new & y & hit[:, j]), extra_neg=expected(new & ~y)))
    write(OUT / f"tail_{index:02d}.csv", rows)


@torch.inference_mode()
def evaluate(index, model, episodes, data):
    agent, _ = load_policy(Path(model["run"]))
    assert (agent.imag_horizon, agent.dynamic_trunc_min_horizon, agent.dynamic_trunc_bypass_prob) == (15, 8, 0.05)
    assert agent.uncer_metric == "wasser" and agent.trunc_kappa.initialized
    torch.manual_seed(56789)
    s, d = agent.rssm.initial(32)
    embeds = torch.cat([agent.encoder({k: data[k][i:i+32] for k in KEYS}) for i in range(0, 501, 32)])
    latent_s, latent_d, losses, errors = [], [], [], []
    for t in range(501):
        s, d, _ = agent.rssm.obs_step(s, d, data["action"][t], embeds[t], data["is_first"][t])
        latent_s.append(s)
        latent_d.append(d)
        reward = agent.reward(agent.rssm.get_feat(s, d))
        y = data["reward"][t, :, None]
        losses.append(-reward.log_prob(y))
        errors.append((y - reward.mode()).flatten())
    stoch, deter = torch.stack(latent_s), torch.stack(latent_d)
    loss, error = torch.stack(losses), torch.stack(errors)
    reset = torch.tensor([int(e["reset_seed"]) - 31001 for e in episodes])
    starts = torch.arange(0, 500, 5)
    arrival = starts + 4
    keys = F.normalize(deter[arrival].flatten(0, 1))
    banks = make_banks(keys, loss[arrival].flatten(), error[arrival].flatten(), reset)
    short = short_prior(agent, stoch, deter, starts, data["action"])
    measure_short(model, index, short, reset.repeat(len(starts)), loss[arrival].flatten(), error[arrival].flatten(), banks)
    print("short checked", index, flush=True)
    score_tail(model, index, agent, stoch, deter, loss, error, reset, banks, data["action"])
    print("tail complete", index, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, choices=range(3), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    models, episodes, data = inputs()
    cohort = [m for m in models if "_eps0.05_recoff_" in m["method"] and m["run"].endswith("_1122")]
    assert len(cohort) == 12
    for index, model in enumerate(cohort):
        if index % 3 == args.part:
            evaluate(index, model, episodes, data)
