"""Frozen-checkpoint CPU evaluation on identical physical resets, no rendering or training.

From repo root: PYTHONPATH=. .venv/bin/python analysis_outputs/hopper_diagnosis_20261123/probe.py
"""
import csv
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from dreamer import Dreamer
from envs import make_env

OUT = Path(__file__).resolve().parent
N = 10


def monitor(raw, samples):
    original = raw.step

    def step(action):
        ts = original(action)
        physics = raw.physics
        h, v = float(physics.height()), float(physics.speed())
        expected = (0.6 <= h <= 2) * np.clip(v / 2, 0, 1)
        if not np.isclose(ts.reward, expected, atol=1e-8):
            raise ValueError((h, v, ts.reward, expected))
        samples.append((h, v, ts.reward))
        return ts

    raw.step = step


def rollout(agent, cfg, sampled, history=None):
    cfg.env.seed = 1
    envs = [make_env(cfg.env, i) for i in range(N)]
    frames = [[] for _ in envs]
    placeholder = np.zeros((64,64,3), dtype=np.uint8)
    for env, samples in zip(envs, frames):
        env.unwrapped.render = lambda: placeholder
        monitor(env.unwrapped._env, samples)
    torch.manual_seed(12345)
    obs = [env.reset() for env in envs]
    state = agent.get_initial_state(N)
    actions, rewards = [], []
    for step in range(500):
        tensor_obs = {k: torch.as_tensor(np.stack([np.atleast_1d(o[k]) for o in obs]))
                      for k in obs[0] if k != "image"}
        act, state = agent.act(tensor_obs, state, eval=not sampled)
        actions.append(act.numpy().copy())
        transitions = [env.step(a) for env, a in zip(envs, act.numpy())]
        obs = [t[0] for t in transitions]
        rewards.append([t[1] for t in transitions])
        if history is not None:
            if step == 0:
                history.append((tensor_obs, None, None))
            following = {k: torch.as_tensor(np.stack([np.atleast_1d(o[k]) for o in obs]))
                         for k in obs[0] if k != "image"}
            history.append((following, act, np.array(rewards[-1])))
        assert all(t[2] == (step == 499) for t in transitions)
    actions, rewards = np.array(actions), np.array(rewards)
    for i, env in enumerate(envs):
        h,v,r = np.array(frames[i]).T
        stand = (h >= 0.6) & (h <= 2)
        assert len(r) == 1000 and np.isclose(sum(r), rewards[:,i].sum(), atol=1e-4)
        a = actions[:,i]
        yield dict(reset_seed=i+1,action="sample" if sampled else "mode",score=sum(r),
                   stand=stand.mean(),forward=(v>0).mean(),full_speed=(v>=2).mean(),
                   forward_and_stand=(r>0).mean(),stand_after100=stand[100:].mean(),
                   mean_height=h.mean(),mean_speed=v.mean(),stand_steps=int(stand.sum()),
                   speed_sum_standing=v[stand].sum(),abs_action=np.abs(a).mean(),
                   action_time_std=a.std(axis=0).mean(),action_saturated=(np.abs(a)>.99).mean())
        env.close()


def load_policy(run):
    cfg=OmegaConf.load(run/".hydra/config.yaml")
    assert cfg.model.encoder.cnn_keys=="$^" and cfg.env.action_repeat==2
    cfg.device=cfg.env.device=cfg.model.device="cpu"
    cfg.model.compile=False
    cfg.model.rssm.device="cpu"
    for name in ("encoder","decoder"):
        cfg.model[name].mlp.device="cpu"
    for name in ("actor","critic","reward","cont"):
        cfg.model[name].device="cpu"
    env=make_env(cfg.env,0)
    agent=Dreamer(cfg.model, env.observation_space,env.action_space).to("cpu")
    env.close()
    ckpt=torch.load(run/"latest.pt", map_location="cpu", weights_only=True)
    agent.load_state_dict(ckpt["agent_state_dict"],strict=True)
    agent.eval()
    return agent,cfg


def main():
    torch.set_num_threads(1)
    with (OUT / "runs.csv").open() as f:
        chosen=[r for r in csv.DictReader(f) if r["eligible"]=="True" and r["task"]=="dmc_hopper_hop"
                and r["obs"]=="proprio" and r["eps"]=="0.05" and r["run"].endswith("_1122")]
    with (OUT/"checkpoint_episodes.csv").open("w", newline="") as f, torch.inference_mode():
        writer=None
        for row in chosen:
            run=Path(row["run"])
            agent,cfg=load_policy(run)
            for sampled in (False,True):
                block=[dict(run=str(run),**ep) for ep in rollout(agent,cfg,sampled)]
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(block[0]))
                    writer.writeheader()
                writer.writerows(block)
                f.flush()
                print(run,sampled, "return", round(np.mean([e["score"] for e in block]),3),flush=True)


if __name__=="__main__":
    main()
