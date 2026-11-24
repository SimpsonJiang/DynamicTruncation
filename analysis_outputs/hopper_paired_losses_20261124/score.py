"""Paired posterior observation and reward losses. No prior scores are read here."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

OUT = Path(__file__).resolve().parent
INPUT = OUT.parent / "hopper_recoff_diverse_20261124"
sys.path.insert(0, str(OUT.parent / "hopper_recon_20261124"))
from decode import KEYS, build
from distributions import symlog

HASHES = {
    "observations.npz": "29b2c806c6f9146e32bd1eb26a635c83be31f114ae40188d73dda73046996263",
    "checkpoints.csv": "05db57efa5e8dae03717c35fa2b52d7cbb16d58dc71d2a0d72fcf7a27aa2c8a2",
    "episodes.csv": "a6c95c27809842e084241b4352a07aaf097cfab30bad9dcb0710d860fa2937ce",
}


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def inputs():
    for name, expected in HASHES.items():
        assert hashlib.sha256((INPUT/name).read_bytes()).hexdigest() == expected
    models = read(INPUT/"checkpoints.csv")
    episodes = read(INPUT/"episodes.csv")
    with np.load(INPUT/"observations.npz") as f:
        data = {k:torch.from_numpy(f[k]) for k in f.files}
    assert (len(models),len(episodes)) == (70,32)
    assert data["action"].shape == (501,32,4) and data["reward"].shape == (501,32)
    assert data["is_first"][0].all() and not data["is_first"][1:].any()
    np.testing.assert_allclose(data["reward"][1:].numpy().sum(0),
                               [float(r["episode_return"]) for r in episodes],rtol=1e-5,atol=1e-5)
    return models,episodes,data


@torch.inference_mode()
def measure(run, data):
    cfg = yaml.load((run/".hydra/config.yaml").read_bytes(),Loader=yaml.CSafeLoader)
    assert not cfg.get("reconstruction",{}).get("enabled",False)
    assert not cfg["model"].get("physics_decoder",{}).get("enabled",False)
    enc,rssm,reward,dec = build(run)
    torch.manual_seed(56789)
    stoch,deter = rssm.initial(32)
    embed = torch.cat([enc({k:data[k][t:t+32] for k in KEYS}) for t in range(0,501,32)])
    records = {k:[] for k in (*KEYS,"rootz","rooty","joints","reward_ce","reward_entropy","reward_mae")}
    ss,dd = [],[]
    for t in range(501):
        stoch,deter,_ = rssm.obs_step(stoch,deter,data["action"][t],embed[t],data["is_first"][t])
        if t==0:
            continue
        ss.append(stoch); dd.append(deter)
        if len(ss)<16 and t!=500:
            continue
        window = slice(t-len(ss)+1,t+1)
        s,d = torch.stack(ss),torch.stack(dd)
        distributions = dec(s,d)
        for k in KEYS:
            y = data[k][window]
            records[k].append(-distributions[k].log_prob(y))
            if k=="position":
                se=(distributions[k]._mode-symlog(y)).square()
                se=torch.where(se<distributions[k]._tol,0,se)
                torch.testing.assert_close(se.sum(-1),records[k][-1])
                for name,part in (("rootz",se[...,0]),("rooty",se[...,1]),("joints",se[...,2:].sum(-1))):
                    records[name].append(part)
        dist = reward(rssm.get_feat(s,d))
        y = data["reward"][window].float().contiguous()
        ce = -dist.log_prob(y.unsqueeze(-1))
        hi = torch.searchsorted(dist.bins,y,right=True)
        lo = hi-1
        mix = (y-dist.bins[lo])/(dist.bins[hi]-dist.bins[lo])
        lp = dist.logits.log_softmax(-1)
        lower = lp.gather(-1,lo.unsqueeze(-1)).squeeze(-1)
        upper = lp.gather(-1,hi.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(ce,-torch.lerp(lower,upper,mix),rtol=2e-5,atol=1e-5)
        entropy = -torch.special.xlogy(mix,mix)-torch.special.xlogy(1-mix,1-mix)
        assert (ce>=entropy-1e-5).all()
        records["reward_ce"].append(ce)
        records["reward_entropy"].append(entropy)
        records["reward_mae"].append((dist.mode().squeeze(-1)-y).abs())
        ss.clear(); dd.clear()
    out={k:torch.cat(v).numpy() for k,v in records.items()}
    assert all(a.shape==(500,32) and np.isfinite(a).all() for a in out.values())
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--part",type=int,required=True)
    args=parser.parse_args()
    assert 0<=args.part<3
    torch.set_num_threads(1)
    models,_,data=inputs()
    folder=OUT/"steps"
    folder.mkdir(exist_ok=True)
    for i,model in enumerate(models):
        if i%3!=args.part:
            continue
        dest=folder/f"{i:02d}.npz"
        if dest.exists():
            continue
        result=measure(Path(model["run"]),data)
        temp=dest.with_suffix(".partial.npz")
        np.savez_compressed(temp,run=model["run"],**result)
        temp.replace(dest)
        print(i,model["run"],flush=True)
