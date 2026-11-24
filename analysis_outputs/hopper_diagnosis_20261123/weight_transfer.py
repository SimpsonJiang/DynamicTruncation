"""Check whether a diagnostic readout transfers to another successful gait and held-out resets."""
import argparse
from pathlib import Path

import torch

from probe import N, load_policy, rollout
from weight_function import DETAILED, SOURCE, extract
from weight_scan import write

OTHER = Path("logdir/CQ_eps0.05_recoff_wasser_symlog_advpositive_only_f64_H15/dmc_hopper_hop_proprio_s1_1122")


@torch.inference_mode()
def main(controls_only=False):
    torch.set_num_threads(1)
    histories = []
    for path in (SOURCE,OTHER):
        behavior,cfg = load_policy(path)
        shapes = behavior.encoder.mlp_shapes
        history = []
        list(rollout(behavior,cfg,False,history))
        histories.append(history)
        del behavior
    controls = []
    for path in (SOURCE,OTHER):
        for dataset,history in zip((SOURCE,OTHER),histories):
            head,h,y = extract(path,shapes,history)
            dist = head._dist(head.last(h))
            pred = dist.mode().squeeze(-1)
            pos = y>=.1
            error = pred-y
            controls.append(dict(model=str(path),behavior=str(dataset),n_positive=int(pos.sum()),
                                 actual_pos=y[pos].mean().item(),pred_pos=pred[pos].mean().item(),
                                 zero_bin_prob_pos=dist.probs[:,:,127][pos].mean().item(),
                                 rmse=error.square().mean().sqrt().item(),
                                 r2=(1-error.square().sum()/(y-y.mean()).square().sum()).item()))
    write("weight_transfer_controls.csv",controls)
    if controls_only:
        return
    results = []
    for name in sorted(DETAILED):
        _,x1,y1 = extract(Path(name),shapes,histories[0])
        head,x2,y2 = extract(Path(name),shapes,histories[1])
        original = head._dist(head.last(x2)).mode().squeeze(-1)
        fit = torch.empty_like(y2)
        time_only = torch.empty_like(y2)
        for parity in (0,1):
            heldout = torch.arange(N)%2==parity
            x = x1[:,~heldout].flatten(0,1).double()
            y = y1[:,~heldout].flatten().double()
            center,scale = x.mean(0),x.std(0,unbiased=False).clamp_min(1e-6)
            x = (x-center)/scale
            coef = torch.linalg.solve(x.T@x + torch.eye(x.shape[1],dtype=x.dtype),x.T@(y-y.mean()))
            fit[:,heldout] = ((x2[:,heldout].double()-center)/scale@coef + y.mean()).float()
            time_only[:,heldout] = y1[:,~heldout].mean(dim=1,keepdim=True)
        for method,pred in (("original",original),("transfer_ridge",fit),("train_mean_at_same_time",time_only)):
            error = pred-y2
            results.append(dict(run=name,source=str(SOURCE),test=str(OTHER),readout=method,
                                n_positive=int((y2>=.1).sum()),rmse=error.square().mean().sqrt().item(),
                                r2=(1-error.square().sum()/(y2-y2.mean()).square().sum()).item(),
                                mae_positive=error[y2>=.1].abs().mean().item(),mae_zero=error[y2==0].abs().mean().item()))
    write("weight_readout_transfer.csv",results)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls-only",action="store_true")
    main(parser.parse_args().controls_only)
