"""Frozen Finger Spin diagnostic. Run stages in order from the repository root with PYTHONPATH=."""

import argparse
import csv
import json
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
RUN = ROOT / "logdir/CC_recon_wasser_symlog_advoff_f64_H15/dmc_finger_spin_proprio_s1_1120"
OUT = ROOT / "logdir/diagnostics/paired_adv_finger_s1_20261123"
LANES, N, K = 8, 32, 16
PREFIXES = (4, 8, 16)
GROUPS = ("nonpositive", "positive", "top_positive")


def save_json(name, obj):
    path = OUT / name
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def csv_rows(name, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def environment(cfg, seed, stack):
    env = make_env(cfg.env, seed - int(cfg.env.seed), physics=True)
    stack.callback(env.close)
    # Rendering is unused by this proprio encoder/decoder and by the physical guard.
    blank = np.zeros((*cfg.env.size, 3), np.uint8)
    env.base.render = lambda: blank
    return env


def load_model(stack):
    config_hash = sha256(RUN / ".hydra/config.yaml")
    cfg = load_config(dict(run=RUN, config_sha256=config_hash), "cpu")
    env = environment(cfg, 60000, stack)
    checkpoint = torch.load(RUN / "latest.pt", weights_only=True, map_location="cpu")
    assert checkpoint["physics_schema"] == env.physics_schema() and checkpoint["physics_dtype"] == "float64"
    cfg.model.physics_decoder.schema = checkpoint["physics_schema"]
    agent = Dreamer(cfg.model, env.observation_space, env.action_space).to("cpu")
    agent.load_state_dict(checkpoint["agent_state_dict"], strict=True)
    agent.requires_grad_(False).eval()
    assert not agent.encoder.cnn_shapes and agent.adv_scale is None and agent.dynamic_trunc_bypass_prob == 0
    assert agent.imag_horizon == 15 and agent.value_ensemble_size == 5 and agent.uncer_metric == "wasser"
    assert bool(agent.trunc_kappa.initialized) and agent.physics_head.norm_updates.item() > 0
    identity = dict(
        checkpoint_sha256=sha256(RUN / "latest.pt"),
        config_sha256=config_hash,
        cutoff=float(agent.trunc_kappa.value),
        normalization_updates=int(agent.physics_head.norm_updates),
        model_seed=int(cfg.seed),
        torch_version=str(torch.__version__),
        run=str(RUN.relative_to(ROOT)),
    )
    return cfg, agent, identity


def act(agent, rows, state):
    keys = list(agent.encoder.mlp_shapes) + ["is_first"]
    obs = {key: torch.from_numpy(np.stack([np.atleast_1d(row.observation[key]) for row in rows])) for key in keys}
    return agent.act(TensorDict(obs, batch_size=[len(rows)]), state, eval=False)


def new_lanes(cfg, seed, stack):
    envs = [environment(cfg, seed + i, stack) for i in range(LANES)]
    profiles = [e.setup_guard() for e in envs]
    assert all(p == profiles[0] and not p.get("failure") for p in profiles)
    return envs, profiles[0]


def calibrate(cfg, agent, identity, stack):
    torch.manual_seed(61001)
    envs, profile = new_lanes(cfg, 61010, stack)
    rc = cfg.reconstruction
    guard = GuardCalibration(profile, rc.calibration_env_steps, rc.validation_env_steps, rc.max_false_reject)
    actions = np.zeros((LANES, agent.act_dim), np.float32)
    done = [True] * LANES
    state = agent.get_initial_state(LANES)
    for phase, budget in (("calibrate", rc.calibration_env_steps), ("validate", rc.validation_env_steps)):
        count = 0
        if phase == "validate":
            for env in envs:
                env.guard.install_thresholds(profile["signature"], guard.thresholds, guard.joint_bounds)
        while count < budget:
            rows = [e.reconstruction_step(a, d, None, phase) for e, a, d in zip(envs, actions, done)]
            for row, reset in zip(rows, done):
                if row.report["failure"] or row.report.get("guard_failure"):
                    raise RuntimeError(str(row.report))
                if not reset:
                    guard.observe(row.report, cfg.env.action_repeat, phase)
                    count += int(cfg.env.action_repeat)
            actions_t, state = act(agent, rows, state)
            actions = actions_t.numpy()
            done = [r.done for r in rows]
            if count and count % 10000 == 0 and not any(done):
                print(phase, count, "rejected", guard.rejected, flush=True)
        assert count == budget
    result = dict(identity=identity, env_seeds=[61010 + i for i in range(LANES)], torch_seed=61001, **guard.export())
    save_json("guard.json", result)
    print("guard ready", guard.ready, "rejections", guard.rejected, "validation", guard.validation_count, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["guard", "pool", "pairs"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with ExitStack() as stack, torch.inference_mode():
        cfg, agent, identity = load_model(stack)
        if args.stage == "guard":
            calibrate(cfg, agent, identity, stack)
        else:
            guard = json.loads((OUT / "guard.json").read_text())
            assert identity == guard["identity"]
            if args.stage == "pool":
                from paired import candidate_pool

                candidate_pool(cfg, agent, identity, stack)
            else:
                from paired import run_pairs

                assert guard["ready"], guard.get("failure")
                run_pairs(cfg, agent, guard, stack)


if __name__ == "__main__":
    main()
