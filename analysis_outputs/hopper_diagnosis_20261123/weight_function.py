"""Functional reward-weight audit on common, physically observed Hopper trajectories."""
import contextlib
import csv
import io
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from networks import MLPHead, MultiEncoder
from probe import N, OUT, load_policy, rollout
from rssm import RSSM
from weight_scan import ZERO, state, write

SOURCE = Path("logdir/CC_eps0.05_recoff_wasser_symlog_advpositive_only_f64_H15/dmc_hopper_hop_proprio_s42_1122")
DETAILED = {str(SOURCE), str(SOURCE).replace("_s42_", "_s1_"), str(SOURCE).replace("advpositive_only", "advoff")}
PREFIX = 128


def modules(run, shapes):
    cfg = OmegaConf.load(run / ".hydra/config.yaml")
    cfg.device = cfg.model.device = cfg.model.encoder.mlp.device = cfg.model.rssm.device = cfg.model.reward.device = "cpu"
    with contextlib.redirect_stdout(io.StringIO()):
        encoder = MultiEncoder(cfg.model.encoder, shapes)
        rssm = RSSM(cfg.model.rssm, encoder.out_dim, 4)
        reward = MLPHead(cfg.model.reward, rssm.feat_size)
    saved = state(run)
    for name,module in (("encoder",encoder),("rssm",rssm),("reward",reward)):
        prefix = name+"."
        params = {k[len(prefix):]: v for k,v in saved.items() if k.startswith(prefix)}
        module.load_state_dict(params, strict=True)
        module.eval()
    return encoder,rssm,reward


def extract(run, shapes, history):
    encoder,rssm,reward = modules(run,shapes)
    torch.manual_seed(12345)
    stoch,deter = rssm.initial(N)
    hidden, targets = [], []
    for obs,action,target in history:
        if action is None:
            action = torch.zeros(N,4)
        embed = encoder(obs)
        stoch,deter,_ = rssm.obs_step(stoch,deter,action,embed,obs["is_first"])
        if target is not None:
            hidden.append(reward.mlp(rssm.get_feat(stoch,deter)))
            targets.append(torch.as_tensor(target,dtype=torch.float32))
    return reward,torch.stack(hidden),torch.stack(targets)


def margin_stats(head, hidden, targets):
    h, y = hidden.flatten(0,1), targets.flatten()
    zero, positive = y == 0, y >= 0.1
    assert zero.any() and positive.any()
    w,b = head.last.weight,head.last.bias
    logits = head.last(h)
    dist = head._dist(logits)
    actual = y[positive]
    hi = torch.searchsorted(dist.bins, actual, right=True)
    lo = hi-1
    q = (actual-dist.bins[lo])/(dist.bins[hi]-dist.bins[lo])
    delta_w = w[ZERO] - torch.lerp(w[lo],w[hi],q[:,None])
    delta_b = b[ZERO] - torch.lerp(b[lo],b[hi],q)
    dot = (delta_w*h[positive]).sum(-1)
    h0 = h[zero].mean(0)
    at_zero_features = delta_w @ h0
    feature_change = (delta_w*(h[positive]-h0)).sum(-1)
    torch.testing.assert_close(dot, at_zero_features+feature_change, atol=4e-5,rtol=1e-5)
    pos_dist = head._dist(logits[positive])
    ce = -pos_dist.log_prob(actual[:,None])
    ce_zero = -pos_dist.log_prob(torch.zeros_like(actual[:,None]))
    torch.testing.assert_close(ce-ce_zero, dot+delta_b, atol=4e-5,rtol=1e-5)
    nobias = head._dist(logits[positive]-b)
    bias_p0 = b.softmax(0)[ZERO]
    yhat = dist.mode().squeeze(-1)
    return dict(n_pos=int(positive.sum()),n_zero=int(zero.sum()),target_positive=actual.mean().item(),
                zero_prob_on_good=pos_dist.probs[:,ZERO].mean().item(),
                zero_prob_on_zero=dist.probs[zero,ZERO].mean().item(),
                zero_prob_without_bias=nobias.probs[:,ZERO].mean().item(),zero_prob_bias_only=bias_p0.item(),
                margin=(ce-ce_zero).mean().item(),bias_margin=delta_b.mean().item(),weight_margin=dot.mean().item(),
                reference_weight_margin=at_zero_features.mean().item(),feature_change=feature_change.mean().item(),
                pred_positive=yhat[positive].mean().item(),ce_positive=ce.mean().item(),
                mae_positive=(actual-yhat[positive]).abs().mean().item(),
                pred_rmse=(y-yhat).square().mean().sqrt().item()),yhat.reshape_as(targets)


def readout_probe(hidden,y,original):
    # Freeze all checkpoint parameters; fit a scalar ridge diagnostic with a fixed penalty.
    # Split by whole episodes. No label from the test episodes is used to fit or normalize.
    predictions = torch.empty_like(y)
    for parity in (0,1):
        test = torch.arange(N)%2==parity
        X = hidden[:,~test].flatten(0,1).double()
        train_y = y[:,~test].flatten().double()
        center, scale = X.mean(0),X.std(0,unbiased=False).clamp_min(1e-6)
        X = (X-center)/scale
        coeff = torch.linalg.solve(X.T@X + torch.eye(X.shape[1],dtype=X.dtype),
                                   X.T@(train_y-train_y.mean()))
        test_x = (hidden[:,test].double()-center)/scale
        predictions[:,test] = (test_x@coeff+train_y.mean()).float()
    results = []
    for name,pred in (("original",original),("held_out_ridge",predictions)):
        e = pred-y
        mask = y>=0.1
        results.append(dict(readout=name,rmse=e.square().mean().sqrt().item(),
                            r2=(1-e.square().sum()/(y-y.mean()).square().sum()).item(),
                            mae_positive=e[mask].abs().mean().item(),mean_positive=pred[mask].mean().item(),
                            mae_zero=e[y==0].abs().mean().item()))
    return results


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    behavior,cfg = load_policy(SOURCE)
    shapes = behavior.encoder.mlp_shapes
    assert list(shapes) == ["position","touch","velocity"]
    history = []
    eps = list(rollout(behavior,cfg,False,history))
    del behavior
    assert len(history)==501
    with (OUT/"weight_scan.csv").open() as f:
        selected = list(csv.DictReader(f))
    selected.sort(key=lambda r:(r["run"] not in DETAILED,r["group"]!="low",r["run"]))
    details,all_stats,fits = [],[],[]
    for i,row in enumerate(selected):
        run = row["run"]
        detailed = run in DETAILED
        head,h,y = extract(Path(run),shapes,history if detailed else history[:PREFIX+1])
        keys = dict(run=run,group=row["group"],score=row["score"])
        prefix,_ = margin_stats(head,h[:PREFIX],y[:PREFIX])
        all_stats.append(dict(**keys,**prefix))
        if detailed:
            np.testing.assert_allclose(y.sum(0), [ep["score"] for ep in eps],atol=1e-4)
            full,pred = margin_stats(head,h,y)
            details.append(dict(**keys,**full))
            fits.extend(dict(**keys,**result) for result in readout_probe(h,y,pred))
        if i+1==len(DETAILED):
            write("weight_margin_full.csv",details)
            write("weight_readout_probe.csv",fits)
        if i==0 or (i+1)%10==0:
            print(f"Checked {i+1}/{len(selected)}",flush=True)
    write("weight_margin_cohort.csv",all_stats)


if __name__=="__main__":
    main()
