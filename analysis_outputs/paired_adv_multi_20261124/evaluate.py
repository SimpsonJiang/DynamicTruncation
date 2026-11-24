"""Pre-filter sampling, matched selection, and paired MuJoCo continuation."""

import json
import sys
from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch
from run_checkpoint import (
    GROUPS,
    MAX_EP,
    OLD,
    TARGET,
    K,
    act,
    environment,
    save,
    write_csv,
)
from tensordict import TensorDict

from reconstruction.controller import Candidate, ReconstructionController
from reconstruction.protocol import PhysicsContext
from truncation import build_truncation_mask, cal_ens_uncertainty

sys.path.append(str(OLD))
from paired import context_arrays, context_json, physical_state  # noqa: E402 (original CPU diagnostic)


def origin_period(t):
    if t == 0:
        return "reset"
    if t <= 16:
        return "steps_1_16"
    return "steps_17_64" if t <= 64 else "steps_65_plus"


def collect(cfg, agent, first, lanes):
    starts = []
    with ExitStack() as stack:
        envs = [environment(cfg, 71000 + first + i, stack) for i in range(lanes)]
        rows = [e.online_step(np.zeros(agent.act_dim, np.float32), reset=True) for e in envs]
        contexts = [e.context() for e in envs]
        state = agent.get_initial_state(lanes)
        t = actual_steps = 0
        while not all(r.done for r in rows):
            actions, state = act(agent, rows, state)
            if t % 4 == 0:
                stoch, deter = state["stoch"].cpu(), state["deter"].cpu()
                for i, e in enumerate(envs):
                    if rows[i].done:
                        continue
                    vector = e.context_vector()
                    if PhysicsContext.from_vector(vector).remaining_steps(contexts[i]) >= K + agent.imag_horizon:
                        starts.append((first + i, t, stoch[i], deter[i], vector, contexts[i]))
            actual_steps += sum(not r.done for r in rows)
            rows = [old if old.done else e.online_step(a) for e, a, old in zip(envs, actions.cpu().numpy(), rows)]
            t += 1
    return starts, actual_steps


def score(agent, starts):
    device = agent.device
    z = torch.stack([s[2] for s in starts]).to(device)
    h = torch.stack([s[3] for s in starts]).to(device)
    features, actions = agent._imagine((z, h), agent.imag_horizon + 1)
    dists = [head(features) for head in agent._frozen_value]
    values = torch.stack([dist.mode() for dist in dists])
    heads = torch.randperm(len(dists), device=device)[:2]
    baseline = values.index_select(0, heads).mean(0)
    u = cal_ens_uncertainty(dists, values, agent.uncer_metric, beta=agent.ucb_beta, distance_space=agent.distance_space)
    mask = build_truncation_mask(u, agent.trunc_kappa.value, agent.dynamic_trunc_min_horizon)
    depth = mask.squeeze(-1).sum(1)
    r = agent._frozen_reward(features).mode()
    c = agent._frozen_cont(features).mean
    ret = agent._lambda_return(torch.zeros_like(c), 1 - c, r, baseline, baseline, 1 - 1 / agent.horizon, agent.lamb)
    ix = (depth < agent.imag_horizon).nonzero().flatten()
    ds = depth[ix]
    adv = (ret[ix, ds, 0] - baseline[ix, ds, 0]).float().cpu().numpy()
    assert np.isfinite(adv).all()
    feature, chain = features[ix, ds].cpu().numpy(), actions[ix].cpu().numpy()
    indices, depths, unc, head_ids = ix.tolist(), ds.tolist(), u[ix, ds, 0].tolist(), heads.tolist()
    result = []
    for j, i in enumerate(indices):
        ep, t, _, _, vector, ctx = starts[i]
        candidate = Candidate(float(adv[j]), 0, (ep, t), feature[j], chain[j], ctx, vector, depths[j])
        result.append((candidate, head_ids, unc[j]))
    return result


def source_block(cfg, agent, identity, out, ep):
    directory = out / "blocks"
    directory.mkdir(exist_ok=True)
    path = directory / f"episodes_{ep:03d}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as b:
            meta = json.loads(str(b["metadata"]))
            assert meta["identity"] == identity and meta["ep"] == ep
            feat, chain, vec = b["feature"], b["chain"], b["vector"]
            ctx = {int(k): context_arrays(v) for k, v in meta["contexts"].items()}
            items = []
            for i, (src, t, d, a, h1, h2, u) in enumerate(meta["rows"]):
                items.append((Candidate(a, 0, (src, t), feat[i], chain[i], ctx[src], vec[i], d), [h1, h2], u))
            return items, meta["starts"], meta["steps"]
    lanes = 16
    torch.manual_seed(70001 + ep)
    starts, steps = collect(cfg, agent, ep, lanes)
    torch.manual_seed(72001 + ep)
    indices = torch.randperm(len(starts)).tolist()
    items = []
    for j in range(0, len(starts), 128):
        items.extend(score(agent, [starts[i] for i in indices[j : j + 128]]))
    meta = dict(
        identity=identity,
        ep=ep,
        starts=len(starts),
        steps=steps,
        contexts={str(c.origin[0]): context_json(c.context) for c, _, _ in items},
        rows=[[*c.origin, c.depth, c.score, *heads, u] for c, heads, u in items],
    )
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(
        tmp,
        metadata=json.dumps(meta),
        feature=np.asarray([c.feature for c, _, _ in items]),
        chain=np.asarray([c.actions for c, _, _ in items]),
        vector=np.asarray([c.context_vector for c, _, _ in items]),
    )
    tmp.replace(path)
    return items, len(starts), steps


def strata(items):
    positive = [c.score for c, _, _ in items if c.score > 0]
    cutoff = float(np.quantile(positive, 0.9)) if positive else None
    cells, groups = {}, []
    for i, (c, _, _) in enumerate(items):
        g = GROUPS[0] if c.score <= 0 else GROUPS[1] if c.score < cutoff else GROUPS[2]
        key = (c.depth, origin_period(c.origin[1]))
        cells.setdefault(key, {name: [] for name in GROUPS})[g].append(i)
        groups.append(g)
    tickets = [key for key, g in sorted(cells.items()) for _ in range(min(map(len, g.values())))]
    return cutoff, cells, groups, tickets


def pool(cfg, agent, identity, out):
    if (out / "selection.json").exists():
        assert json.loads((out / "selection.json").read_text())["identity"] == identity
        return
    items = []
    proposed = steps = 0
    for ep in range(0, MAX_EP, 16):
        block, n, s = source_block(cfg, agent, identity, out, ep)
        items.extend(block)
        proposed += n
        steps += s
        q, cells, groups, tickets = strata(items)
        print("source_episodes", ep + 16, "eligible", len(items), "matched", len(tickets), flush=True)
        if ep + 16 >= 32 and len(tickets) >= TARGET:
            break
    count = min(TARGET, len(tickets))
    rng = np.random.default_rng(73001)
    quotas = Counter(tickets[i] for i in rng.choice(len(tickets), count, replace=False)) if count else Counter()
    chosen = []
    for cell, size in sorted(quotas.items()):
        for g in GROUPS:
            chosen.extend(rng.choice(cells[cell][g], size, replace=False).tolist())
    rng.shuffle(chosen)
    chosen_set = set(chosen)
    catalog = [
        dict(
            id=i,
            episode=c.origin[0],
            source_step=c.origin[1],
            period=origin_period(c.origin[1]),
            depth=c.depth,
            adv=c.score,
            group=groups[i],
            head1=h[0],
            head2=h[1],
            uncertainty=u,
            selected=i in chosen_set,
        )
        for i, (c, h, u) in enumerate(items)
    ]
    write_csv(out / "eligible.csv", catalog)
    feats, actions, cores, vectors, contexts = [], [], [], [], {}
    for i in chosen:
        c = items[i][0]
        req = ReconstructionController._request(SimpleNamespace(agent=agent), c, K)
        feats.append(c.feature)
        actions.append(c.actions[c.depth])
        cores.append(req["core"])
        vectors.append(req["context_vector"])
        contexts[str(c.origin[0])] = context_json(c.context)
    np.savez_compressed(out / "selected.npz", features=feats, actions=actions, cores=cores, vectors=vectors)
    save(
        out / "selection.json",
        dict(
            identity=identity,
            cutoff90=q,
            proposed=proposed,
            eligible=len(items),
            source_steps=steps,
            source_episodes=ep + 16,
            available=dict(Counter(groups)),
            n_per_group=count,
            quotas={f"{d}/{s}": v for (d, s), v in quotas.items()},
            records=[catalog[i] for i in chosen],
            contexts=contexts,
        ),
    )


def continuation(env, agent, req, feature, first, noise_seed):
    row = env.reconstruction_step(first, True, req, "off")
    if row.report["failure"]:
        return None, dict(
            root=False, rewards=[], failure=row.report["failure_details"] | {"reason": row.report["failure"]}
        )
    assert row.report["root"] and not row.done
    np.testing.assert_allclose(row.core, req["core"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(row.context_vector, req["context_vector"])
    start = physical_state(env)
    torch.manual_seed(noise_seed)
    obs = TensorDict({"is_branch": torch.ones(1, 1, dtype=torch.bool, device=agent.device)}, [1], device=agent.device)
    action, state = agent.act_with_seeds(obs, agent.get_initial_state(1), feature[None], first[None])
    np.testing.assert_array_equal(action[0].cpu().numpy(), first)
    rewards = []
    terminal = False
    for t in range(K):
        row = env.reconstruction_step(action[0].cpu().numpy(), False, None, "off")
        if row.report["failure"]:
            return start, dict(
                root=True, rewards=rewards, failure=row.report["failure_details"] | {"reason": row.report["failure"]}
            )
        assert row.report["branch"] and np.isfinite(row.reward)
        rewards.append(float(row.reward))
        if row.done:
            terminal = bool(row.observation["is_terminal"])
            if t < K - 1:
                assert terminal, "Unexpected source time limit inside the reserved window"
                rewards += [0.0] * (K - len(rewards))
            break
        action, state = act(agent, [row], state)
    return start, dict(root=True, rewards=rewards, failure=None, terminal=terminal)


def pairs(cfg, agent, identity, guard, out, stack):
    selected = json.loads((out / "selection.json").read_text())
    assert selected["identity"] == identity == guard["identity"] and guard["ready"]
    n = selected["n_per_group"]
    assert len(selected["records"]) == 3 * n
    if n == 0:
        save(out / "outcome.json", dict(status="no_matched_candidates", identity=identity, n_per_group=0))
        return
    env = environment(cfg, 79001, stack)
    profile = env.setup_guard()
    assert profile["signature"] == guard["profile"]["signature"]
    env.guard.install_thresholds(profile["signature"], guard["thresholds"], guard["joint_bounds"])
    env.reconstruction_step(np.zeros(agent.act_dim, np.float32), True, None, "off")
    parts = out / "pair_parts"
    parts.mkdir(exist_ok=True)
    result = []
    with np.load(out / "selected.npz", allow_pickle=False) as arr:
        features, actions, cores, vectors = [arr[k] for k in ("features", "actions", "cores", "vectors")]
    for j, record in enumerate(selected["records"]):
        path = parts / f"{j:03d}.json"
        if path.exists():
            entry = json.loads(path.read_text())
            assert all(entry[k] == v for k, v in record.items())
            result.append(entry)
            continue
        feature, first = features[j], actions[j]
        req = dict(
            context=context_arrays(selected["contexts"][str(record["episode"])]),
            core=cores[j],
            context_vector=vectors[j],
            length=K,
        )
        torch.manual_seed(800000 + record["id"])
        fresh = agent._frozen_actor(torch.from_numpy(feature[None]).to(agent.device)).rsample()[0].cpu().numpy()
        noise = 900000 + record["id"]
        arms, roots = {}, {}
        for arm in ("A", "B") if j % 2 == 0 else ("B", "A"):
            roots[arm], arms[arm] = continuation(env, agent, req, feature, first if arm == "A" else fresh, noise)
            if arm == "A" and arms["A"]["failure"] is None and not (out / "null_control.json").exists():
                end = physical_state(env)
                again, trial = continuation(env, agent, req, feature, first, noise)
                assert (
                    trial == arms["A"]
                    and np.array_equal(again, roots["A"])
                    and np.array_equal(end, physical_state(env))
                )
                save(out / "null_control.json", dict(identical_root_rewards_and_final_state=True, id=record["id"], K=K))
        same = roots["A"] is not None and np.array_equal(roots["A"], roots["B"])
        assert same or (roots["A"] is None and roots["B"] is None)
        entry = dict(
            **record,
            identical_root=bool(same),
            first_A=first.tolist(),
            first_B=fresh.tolist(),
            common_noise_seed=noise,
            A=arms["A"],
            B=arms["B"],
        )
        save(path, entry)
        result.append(entry)
        if (j + 1) % 16 == 0:
            print("paired", j + 1, flush=True)
    save(out / "pairs.json", result)
    save(
        out / "outcome.json",
        dict(
            status="complete" if n == TARGET else "partial_candidate_supply",
            identity=identity,
            n_per_group=n,
            attempted_pairs=len(result),
            full_pairs=sum(min(len(r["A"]["rewards"]), len(r["B"]["rewards"])) == K for r in result),
        ),
    )
