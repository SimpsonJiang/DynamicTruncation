"""Assemble and validate the capacity checks and independently replay saved witnesses."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from probe_capacity import OUT,MLPHead,state,inputs


def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    models,episodes,data=inputs()
    truth=data["reward"][1:].numpy()
    results=[]; own=[]; artificial=[]; examples=[]; randomized=[]
    for path in sorted(OUT.glob("model_*.json")):
        i=int(path.stem.split("_")[-1])
        r=json.loads(path.read_text())
        assert models[i]==r["model"]
        meta=dict(id=i,run=r["model"]["run"],group=r["model"]["group"],eval=r["model"]["eval"])
        for row in r["metrics"]:
            results.append(dict(**meta,mean_true=None,**{k:v for k,v in row.items() if k!="mean_true"}))
            results[-1]["mean_true"]=row.get("mean_true")
            assert row["above1"]<=row["above50"]<=row["above10"]<=row["above01"]<=row["n"]
        mx=r["max_observed"]
        j=next(j for j,e in enumerate(episodes) if e["source"]==mx["source"] and int(e["reset_seed"])==mx["reset"])
        assert float(truth[mx["decision"]-1,j])==mx["truth"] and mx["prediction"]==r["metrics"][0]["max"]
        examples.append(dict(**meta,**mx,**r["counts"]))
        for a in r["constructed"]:
            artificial.append(dict(**meta,**a))
        if meta["group"]!="low":continue
        a=json.loads((OUT/f"own_{i:02d}.json").read_text())
        assert a["model"]==r["model"]
        own.extend(dict(**meta,**o) for o in a["metrics"])
        run=Path(meta["run"])
        cfg=OmegaConf.load(run/".hydra/config.yaml");cfg.device=cfg.model.reward.device="cpu"
        head=MLPHead(cfg.model.reward,2560)
        head.load_state_dict({k[7:]:v for k,v in state(run).items() if k.startswith("reward.")},strict=True)
        with np.load(OUT/f"witness_{i:02d}.npz") as w:
            original=torch.from_numpy(w["original"]); changed=torch.from_numpy(w["constructed"])
            assert torch.equal(original[:,:512],changed[:,:512]) and (changed[:,512:].abs()<=1).all()
            assert (original-changed).abs().max()<=.050001
            p=head(changed).mode().squeeze(-1).numpy()
            np.testing.assert_array_equal(p,w["pred_after"])
            randomized.append(dict(**meta,original_max=w["pred_before"].max(),
                                   random_max=w["random_control"].max(),random_ge_point1=int((w["random_control"]>=.1).sum()),
                                   random_n=w["random_control"].size,targeted_min=p.min(),
                                   targeted_max=p.max(),targeted_ge_half=int((p>=.5).sum()),targeted_n=p.size))
    assert len(own)==24 and len(results)==96 and len(artificial)==48
    write("natural.csv",results);write("own_policy.csv",own);write("constructed.csv",artificial)
    write("real_maxima.csv",examples);write("witness_checks.csv",randomized)


if __name__=="__main__":
    main()
