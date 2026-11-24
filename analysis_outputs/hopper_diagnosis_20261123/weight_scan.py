"""Read saved Hopper proprio reward parameters. Run from the repository root."""
import csv
import json
from pathlib import Path

import torch
import yaml

OUT = Path(__file__).resolve().parent
ZERO = 127


def write(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def completed():
    for path in sorted(Path("logdir").rglob(".hydra/config.yaml")):
        run = path.parent.parent
        cfg = yaml.load(path.read_bytes(), Loader=yaml.CSafeLoader)
        if cfg["env"]["task"] != "dmc_hopper_hop" or cfg["env"]["encoder"]["cnn_keys"] != "$^":
            continue
        if not (run / "latest.pt").exists():
            continue
        evals = []
        for line in (run / "metrics.jsonl").read_bytes().splitlines(keepends=True):
            if line.endswith(b"\n") and b'"episode/eval_score"' in line:
                row = json.loads(line)
                evals.append((row["step"], row["episode/eval_score"]))
        interval = 0 if cfg["trainer"].get("eval_at_last") else cfg["trainer"]["eval_every"]
        if evals and evals[-1][0] >= cfg["env"]["steps"] - interval:
            assert all(a[0] < b[0] for a,b in zip(evals,evals[1:]))
            yield run, cfg, evals[-1][1]


def state(run):
    return torch.load(run / "latest.pt", mmap=True, weights_only=True, map_location="cpu")["agent_state_dict"]


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    runs, bins = [], []
    for run,cfg,score in completed():
        s = state(run)
        head = {k.removeprefix("reward."): v for k,v in s.items() if k.startswith("reward.")}
        assert all(torch.isfinite(v).all() for v in head.values())
        assert all(torch.equal(v,s["_frozen_reward."+k]) for k,v in head.items())
        w = head["last.weight"].double()
        b = head["last.bias"].double()
        a = head["mlp.layers.reward_linear0.weight"].double()
        norm = head["mlp.layers.reward_norm0.weight"].double()
        assert w.shape == (255,256) and a.shape == (256,2560)
        rc = cfg["model"]["reward"]
        assert rc["outscale"] == 0 and rc["dist"]["name"] == "symexp_twohot" and rc["dist"]["bin_num"] == 255
        # Hopper's decision reward is in [0,2]. The TwoHot target support is 127..134.
        distinct = ((w != w[0]).any(dim=1) | (b != b[0]))
        outside = torch.ones(255,dtype=torch.bool)
        outside[ZERO:ZERO+8] = False
        reference = w[0]
        active_w = w[ZERO:ZERO+8] - reference
        singular = torch.linalg.svdvals(active_w)
        norm_row = active_w.norm(dim=1)
        runs.append(dict(run=str(run),score=score,seed=cfg["seed"],date=run.name.split("_")[-1],
                         group="low" if score<1 else "high" if score>=50 else "middle",
                         n_finite_params=sum(v.numel() for v in head.values()),
                         hidden_weight_rms=a.square().mean().sqrt().item(),
                         hidden_bias_rms=head["mlp.layers.reward_linear0.bias"].square().mean().sqrt().item(),
                         rmsnorm_mean=norm.mean().item(),readout_frobenius=w.norm().item(),
                         zero_minus_ref_norm=norm_row[0].item(),
                         near_one_minus_ref_norm=norm_row[4:6].mean().item(),
                         top_minus_ref_norm=norm_row[-1].item(),zero_bias=b[ZERO].item(),
                         max_abs_bias=b.abs().max().item(),differing_rows=int(distinct.sum()),
                         outside_differing=int(distinct[outside].sum()),
                         active_top_singular_energy=(singular[0]**2/singular.square().sum()).item()))
        for i in range(ZERO,ZERO+8):
            bins.append(dict(run=str(run),bin=i,reward=float(torch.expm1(torch.tensor((i-ZERO)*20/127))),
                             bias=b[i].item(),bias_gap_vs_zero=(b[ZERO]-b[i]).item(),
                             raw_norm=w[i].norm().item(),norm_relative_to_unused=(w[i]-reference).norm().item(),
                             norm_relative_to_zero=(w[i]-w[ZERO]).norm().item(),identical_to_unused=not bool(distinct[i])))
    write("weight_scan.csv",runs)
    write("weight_bins.csv",bins)


if __name__=="__main__":
    main()
