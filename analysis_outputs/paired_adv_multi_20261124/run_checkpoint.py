"""Frozen GPU replication of the paired action diagnostic on the nine selected CC runs."""

import argparse
import csv
import fcntl
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from dreamer import Dreamer
from envs import make_env
from physics_probe.common import load_config, sha256
from reconstruction.guard import GuardCalibration

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "logdir/diagnostics/paired_adv_multi_20261124"
RUNS = ROOT / "logdir/CC_recon_wasser_symlog_advoff_f64_H15"
OLD = ROOT / "analysis_outputs/paired_adv_finger_s1_20261123"
SEEDS = (1, 42, 100)
TASKS = ("finger_spin", "hopper_hop", "quadruped_run")
K, TARGET, MAX_EP = 16, 32, 512
GROUPS = ("nonpositive", "positive", "top_positive")


def save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def environment(cfg, seed, stack):
    env = make_env(cfg.env, seed - int(cfg.env.seed), physics=True)
    stack.callback(env.close)
    image = np.zeros((*cfg.env.size, 3), dtype=np.uint8)
    env.base.render = lambda: image  # The proprio model consumes no pixels.
    return env


def model(task, seed, stack):
    run = RUNS / f"dmc_{task}_proprio_s{seed}_1120"
    entry = dict(run=run, config_sha256=sha256(run / ".hydra/config.yaml"))
    cfg = load_config(entry, "cuda:0")
    env = environment(cfg, 60000, stack)
    ckpt = torch.load(run / "latest.pt", weights_only=True, map_location="cpu")
    assert cfg.seed == seed and cfg.env.task == "dmc_" + task
    assert ckpt["physics_schema"] == env.physics_schema() and ckpt["physics_dtype"] == "float64"
    cfg.model.physics_decoder.schema = ckpt["physics_schema"]
    agent = Dreamer(cfg.model, env.observation_space, env.action_space).to("cuda:0")
    agent.load_state_dict(ckpt["agent_state_dict"], strict=True)
    agent.requires_grad_(False).eval()
    assert not agent.encoder.cnn_shapes and agent.adv_scale is None and agent.dynamic_trunc_bypass_prob == 0
    assert agent.imag_horizon == 15 and agent.dynamic_trunc_min_horizon == 8
    assert agent.value_ensemble_size == 5 and agent.uncer_metric == "wasser" and agent.distance_space == "symlog"
    assert bool(agent.trunc_kappa.initialized) and agent.physics_head.norm_updates.item() > 0
    identity = dict(
        task=task,
        seed=seed,
        checkpoint_sha256=sha256(run / "latest.pt"),
        config_sha256=entry["config_sha256"],
        run=str(run.relative_to(ROOT)),
        cutoff=agent.trunc_kappa.value.item(),
        normalization_updates=agent.physics_head.norm_updates.item(),
    )
    return cfg, agent, identity


def act(agent, rows, state):
    obs = {
        key: torch.as_tensor(np.stack([np.atleast_1d(r.observation[key]) for r in rows]), device=agent.device)
        for key in [*agent.encoder.mlp_shapes, "is_first"]
    }
    return agent.act(TensorDict(obs, batch_size=[len(rows)], device=agent.device), state, eval=False)


def calibrate(cfg, agent, identity, out):
    if (out / "guard.json").exists():
        g = json.loads((out / "guard.json").read_text())
        assert g["identity"] == identity
        return g
    n = 25  # Divides both nominal step budgets exactly with action_repeat=2.
    torch.manual_seed(61001)
    with ExitStack() as stack:
        envs = [environment(cfg, 61010 + i, stack) for i in range(n)]
        profiles = [e.setup_guard() for e in envs]
        assert all(p == profiles[0] and not p.get("failure") for p in profiles)
        rc = cfg.reconstruction
        guard = GuardCalibration(profiles[0], rc.calibration_env_steps, rc.validation_env_steps, rc.max_false_reject)
        actions = np.zeros((n, agent.act_dim), np.float32)
        done = [True] * n
        state = agent.get_initial_state(n)
        for phase, budget in (("calibrate", rc.calibration_env_steps), ("validate", rc.validation_env_steps)):
            if phase == "validate":
                for e in envs:
                    e.guard.install_thresholds(profiles[0]["signature"], guard.thresholds, guard.joint_bounds)
            count = 0
            while count < budget:
                rows = [e.reconstruction_step(a, d, None, phase) for e, a, d in zip(envs, actions, done)]
                for row, reset in zip(rows, done):
                    if row.report["failure"] or row.report.get("guard_failure"):
                        raise RuntimeError(str(row.report))
                    if not reset:
                        guard.observe(row.report, int(cfg.env.action_repeat), phase)
                        count += int(cfg.env.action_repeat)
                actions_t, state = act(agent, rows, state)
                actions = actions_t.cpu().numpy()
                done = [r.done for r in rows]
                if count and count % 10000 == 0 and not any(done):
                    print(phase, count, "rejected", guard.rejected, flush=True)
            assert count == budget
    g = dict(identity=identity, lanes=n, torch_seed=61001, **guard.export())
    save(out / "guard.json", g)
    return g


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("stage", choices=["guard", "pool", "pairs"])
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("6", "7") or torch.cuda.device_count() != 1:
        raise RuntimeError("Worker must see exactly one of physical GPU 6 or 7.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.05, device=0)
    torch.set_float32_matmul_precision("highest")
    out = BASE / f"{args.task}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, torch.inference_mode():
        lock = stack.enter_context((out / "worker.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg, agent, identity = model(args.task, args.seed, stack)
        if (out / "outcome.json").exists():
            assert json.loads((out / "outcome.json").read_text())["identity"] == identity
            return
        guard = calibrate(cfg, agent, identity, out)
        print("guard", guard["ready"], guard["rejected_policy_steps"], guard["failure"], flush=True)
        if not guard["ready"]:
            save(out / "outcome.json", dict(status="guard_failed", identity=identity, reason=guard["failure"]))
            return
        if args.stage == "pool":
            from evaluate import pool

            pool(cfg, agent, identity, out)
        if args.stage == "pairs":
            from evaluate import pairs

            pairs(cfg, agent, identity, guard, out, stack)
        print(
            "STAGE_OK",
            args.stage,
            "GPU",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "peak_reserved_MiB",
            torch.cuda.max_memory_reserved() / 2**20,
            flush=True,
        )


if __name__ == "__main__":
    main()
