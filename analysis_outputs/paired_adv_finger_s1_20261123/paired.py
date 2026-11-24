"""Generate pre-filter candidates, depth-match groups, and run real paired branches."""

import json
from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from experiment import GROUPS, LANES, OUT, K, N, act, csv_rows, environment, save_json
from tensordict import TensorDict

from reconstruction.controller import Candidate, ReconstructionController
from reconstruction.protocol import PhysicsContext
from truncation import build_truncation_mask, cal_ens_uncertainty


def collect_origins(cfg, agent, first_episode):
    # One full episode per seed, independent of guard calibration and paired outcomes.
    starts = []
    with ExitStack() as stack:
        envs = [environment(cfg, 71000 + first_episode + i, stack) for i in range(LANES)]
        action = np.zeros((LANES, agent.act_dim), np.float32)
        rows = [e.online_step(a, reset=True) for e, a in zip(envs, action)]
        contexts = [e.context() for e in envs]
        state = agent.get_initial_state(LANES)
        step = 0
        while not all(row.done for row in rows):
            assert not any(row.done for row in rows), "Finger Spin time-limit synchrony changed"
            actions, state = act(agent, rows, state)
            if step % 4 == 0:
                for i, env in enumerate(envs):
                    vector = env.context_vector()
                    if PhysicsContext.from_vector(vector).remaining_steps(contexts[i]) >= K + agent.imag_horizon:
                        starts.append(
                            (first_episode + i, step, state["stoch"][i], state["deter"][i], vector, contexts[i])
                        )
            rows = [e.online_step(a) for e, a in zip(envs, actions.numpy())]
            step += 1
    return starts, step * LANES


def score_batch(agent, starts):
    stoch = torch.stack([s[2] for s in starts])
    deter = torch.stack([s[3] for s in starts])
    features, actions = agent._imagine((stoch, deter), agent.imag_horizon + 1)
    distributions = [head(features) for head in agent._frozen_value]
    values = torch.stack([dist.mode() for dist in distributions])
    pair = torch.randperm(agent.value_ensemble_size)[:2]
    baseline = values[pair].mean(0)
    uncertainty = cal_ens_uncertainty(
        distributions, values, agent.uncer_metric, beta=agent.ucb_beta, distance_space=agent.distance_space
    )
    mask = build_truncation_mask(uncertainty, agent.trunc_kappa.value, agent.dynamic_trunc_min_horizon)
    depths = mask.squeeze(-1).sum(1)
    cont = agent._frozen_cont(features).mean
    reward = agent._frozen_reward(features).mode()
    ret = agent._lambda_return(
        torch.zeros_like(cont), 1 - cont, reward, baseline, baseline, 1 - 1 / agent.horizon, agent.lamb
    )
    adv = (ret - baseline[:, :-1]).float()
    accepted = []
    for i in (depths < agent.imag_horizon).nonzero().flatten().tolist():
        d = int(depths[i])
        score = float(adv[i, d, 0])
        assert np.isfinite(score)
        ep, t, _, _, vector, ctx = starts[i]
        record = Candidate(score, 0, (ep, t), features[i, d].numpy().copy(), actions[i].numpy().copy(), ctx, vector, d)
        accepted.append((record, pair.tolist(), float(uncertainty[i, d, 0])))
    return accepted


def group_indices(candidates):
    scores = np.array([r.score for r, _, _ in candidates])
    positive = scores[scores > 0]
    if not len(positive):
        return None, {}, []
    q = float(np.quantile(positive, 0.9))
    by_depth = {}
    labels = []
    for i, (r, _, _) in enumerate(candidates):
        g = GROUPS[0] if r.score <= 0 else GROUPS[1] if r.score < q else GROUPS[2]
        by_depth.setdefault(r.depth, {s: [] for s in GROUPS})[g].append(i)
        labels.append(g)
    return q, by_depth, labels


def context_json(context):
    return {
        k: (
            {n: dict(data=x.tolist(), shape=list(x.shape), dtype=x.dtype.str) for n, x in v.items()}
            if k == "defaults"
            else v.tolist() if isinstance(v, np.ndarray) else v
        )
        for k, v in context.items()
    }


def context_arrays(saved):
    ctx = saved.copy()
    for key in ("action_high", "action_low"):
        ctx[key] = np.asarray(ctx[key], dtype=np.float32)
    ctx["defaults"] = {
        k: np.asarray(v["data"], dtype=v["dtype"]).reshape(v["shape"]) for k, v in saved["defaults"].items()
    }
    return ctx


def score_block(cfg, agent, identity, ep):
    # Each block is independently seeded and persisted before any outcomes are read.
    directory = OUT / "candidate_blocks"
    directory.mkdir(exist_ok=True)
    path = directory / f"episodes_{ep:03d}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as b:
            meta = json.loads(str(b["metadata"]))
            assert meta["identity"] == identity and meta["ep"] == ep
            records = []
            for i, (origin, t, depth, score, h1, h2, unc) in enumerate(meta["records"]):
                ctx = context_arrays(meta["contexts"][str(origin)])
                record = Candidate(
                    score, 0, (origin, t), b["features"][i], b["actions"][i], ctx, b["vectors"][i], depth
                )
                records.append((record, [h1, h2], unc))
            return records, meta["proposed"], meta["steps"]
    torch.manual_seed(70001 + ep)
    starts, steps = collect_origins(cfg, agent, ep)
    torch.manual_seed(72001 + ep)
    order = torch.randperm(len(starts)).tolist()
    records = []
    for j in range(0, len(order), 32):
        records.extend(score_batch(agent, [starts[i] for i in order[j : j + 32]]))
    meta = dict(
        identity=identity,
        ep=ep,
        proposed=len(starts),
        steps=steps,
        contexts={str(r.origin[0]): context_json(r.context) for r, _, _ in records},
        records=[[*r.origin, r.depth, r.score, *heads, unc] for r, heads, unc in records],
    )
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(
        tmp,
        metadata=json.dumps(meta),
        features=np.asarray([r.feature for r, _, _ in records]),
        actions=np.asarray([r.actions for r, _, _ in records]),
        vectors=np.asarray([r.context_vector for r, _, _ in records]),
    )
    tmp.replace(path)
    return records, len(starts), steps


def candidate_pool(cfg, agent, identity, stack):
    records, proposed, source_steps = [], 0, 0
    for ep in range(0, 512, LANES):
        block, block_starts, steps = score_block(cfg, agent, identity, ep)
        source_steps += steps
        proposed += block_starts
        records.extend(block)
        q, by_depth, labels = group_indices(records)
        capacity = [d for d, groups in sorted(by_depth.items()) for _ in range(min(map(len, groups.values())))]
        print("source episodes", ep + LANES, "eligible", len(records), "matched capacity", len(capacity), flush=True)
        if ep + LANES >= 32 and len(capacity) >= N:
            break
    if len(capacity) < N:
        raise RuntimeError(f"Insufficient depth overlap after {ep+LANES} episodes: {len(capacity)}")
    rng = np.random.default_rng(73001)
    counts = Counter(rng.choice(capacity, size=N, replace=False).tolist())
    selected = []
    for d, count in sorted(counts.items()):
        for g in GROUPS:
            selected.extend(rng.choice(by_depth[d][g], count, replace=False).tolist())
    rng.shuffle(selected)
    assert len(set(selected)) == 3 * N
    selected_set = set(selected)
    catalog = []
    for i, (r, heads, score_u) in enumerate(records):
        catalog.append(
            dict(
                id=i,
                episode=r.origin[0],
                source_step=r.origin[1],
                depth=r.depth,
                adv=r.score,
                group=labels[i],
                head1=heads[0],
                head2=heads[1],
                uncertainty=score_u,
                selected=i in selected_set,
            )
        )
    csv_rows("eligible.csv", catalog)
    features, actions, cores, vectors, contexts = [], [], [], [], {}
    selected_rows = []
    for i in selected:
        r = records[i][0]
        # Call the same decoder/context advancement used in production scheduling.
        req = ReconstructionController._request(SimpleNamespace(agent=agent), r, K)
        cores.append(req["core"])
        vectors.append(req["context_vector"])
        features.append(r.feature)
        actions.append(r.actions[r.depth])
        contexts[str(r.origin[0])] = context_json(r.context)
        selected_rows.append(catalog[i])
    np.savez_compressed(OUT / "selected.npz", features=features, actions=actions, cores=cores, vectors=vectors)
    save_json(
        "selected.json",
        dict(
            identity=identity,
            cutoff90=q,
            records=selected_rows,
            contexts=contexts,
            proposed=proposed,
            eligible=len(records),
            counts=dict(Counter(labels)),
            selected_depth_counts_per_group=dict(counts),
            source_episodes=ep + LANES,
            source_policy_steps=source_steps,
        ),
    )


def physical_state(env):
    model, data = env.physics.model.ptr, env.physics.data.ptr
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    integration = np.empty(mujoco.mj_stateSize(model, spec), dtype=np.float64)
    mujoco.mj_getState(model, data, integration, spec)
    return integration


def continuation(env, agent, request, feature, first, seed):
    row = env.reconstruction_step(first, True, request, "off")
    if row.report["failure"]:
        return None, dict(
            root=False, rewards=[], failure=row.report["failure_details"] | {"reason": row.report["failure"]}
        )
    assert row.report["root"] and not row.done
    snapshot = physical_state(env)
    assert np.array_equal(row.core, request["core"]) and np.array_equal(row.context_vector, request["context_vector"])
    torch.manual_seed(seed)
    root = TensorDict({"is_branch": torch.ones(1, 1, dtype=torch.bool)}, batch_size=[1])
    action, state = agent.act_with_seeds(root, agent.get_initial_state(1), feature[None], first[None])
    assert np.array_equal(action[0].numpy(), first)
    rewards = []
    for t in range(K):
        row = env.reconstruction_step(action[0].numpy(), False, None, "off")
        if row.report["failure"]:
            return snapshot, dict(
                root=True, rewards=rewards, failure=row.report["failure_details"] | {"reason": row.report["failure"]}
            )
        assert row.report["branch"]
        rewards.append(float(row.reward))
        if row.done:
            assert t == K - 1, "Unexpected early end with sufficient Finger Spin time budget"
            break
        action, state = act(agent, [row], state)
    return snapshot, dict(root=True, rewards=rewards, failure=None)


def run_pairs(cfg, agent, guard, stack):
    data = json.loads((OUT / "selected.json").read_text())
    assert data["identity"] == guard["identity"]
    env = environment(cfg, 79001, stack)
    profile = env.setup_guard()
    env.guard.install_thresholds(guard["profile"]["signature"], guard["thresholds"], guard["joint_bounds"])
    assert profile["signature"] == guard["profile"]["signature"]
    env.reconstruction_step(np.zeros(agent.act_dim, np.float32), True, None, "off")
    arrays = np.load(OUT / "selected.npz")
    results = []
    for j, record in enumerate(data["records"]):
        feature, cand = arrays["features"][j], arrays["actions"][j]
        req = dict(
            context=context_arrays(data["contexts"][str(record["episode"])]),
            core=arrays["cores"][j],
            context_vector=arrays["vectors"][j],
            length=K,
        )
        torch.manual_seed(800000 + record["id"])
        fresh = agent._frozen_actor(torch.from_numpy(feature[None])).rsample()[0].numpy()
        arms, roots = {}, {}
        for arm in ("A", "B") if j % 2 == 0 else ("B", "A"):
            roots[arm], arms[arm] = continuation(
                env, agent, req, feature, cand if arm == "A" else fresh, 900000 + record["id"]
            )
        assert arms["A"]["root"] == arms["B"]["root"]
        same = roots["A"] is not None and np.array_equal(roots["A"], roots["B"])
        assert same or (roots["A"] is None and roots["B"] is None)
        results.append(
            dict(
                **record,
                identical_root=bool(same),
                first_A=cand.tolist(),
                first_B=fresh.tolist(),
                common_noise_seed=900000 + record["id"],
                A=arms["A"],
                B=arms["B"],
            )
        )
        if (j + 1) % 24 == 0:
            print("paired", j + 1, flush=True)
    save_json("pairs.json", results)
