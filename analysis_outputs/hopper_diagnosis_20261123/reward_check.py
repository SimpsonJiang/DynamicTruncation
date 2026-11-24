"""Compare posterior reward predictions on identical recorded observations and actions."""
import csv
from pathlib import Path

import numpy as np
import torch
from probe import N, OUT, load_policy, rollout


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    agents={}
    for mode in ("off","positive_only"):
        run=Path(f"logdir/CC_eps0.05_recoff_wasser_symlog_adv{mode}_f64_H15/dmc_hopper_hop_proprio_s42_1122")
        agents[mode]=load_policy(run)
    rows=[]
    for source,(behavior, cfg) in agents.items():
        history=[]
        scores=[ep["score"] for ep in rollout(behavior,cfg,False,history)]
        for model,(agent,_) in agents.items():
            torch.manual_seed(12345)
            state=agent.get_initial_state(N)
            stoch,deter=state["stoch"],state["deter"]
            predicted,actual=[],[]
            for observations,prev_action,rewards in history:
                action=state["prev_action"] if prev_action is None else prev_action
                embed=agent._frozen_encoder(observations)
                stoch,deter,_=agent._frozen_rssm.obs_step(stoch,deter,action,embed,observations["is_first"])
                if rewards is not None:
                    feat=agent._frozen_rssm.get_feat(stoch,deter)
                    predicted.append(agent._frozen_reward(feat).mode().flatten().numpy())
                    actual.append(rewards)
            y,p=np.asarray(actual),np.asarray(predicted)
            np.testing.assert_allclose(y.sum(axis=0),scores,atol=1e-4)
            for name,mask in (("all",np.ones_like(y,dtype=bool)),("zero",y==0),("positive_0.1",y>=0.1)):
                rows.append(dict(policy=source,reward_model=model,steps=name,n=int(mask.sum()),
                                 actual=y[mask].mean() if mask.any() else None,
                                 predicted=p[mask].mean() if mask.any() else None,
                                 mae=np.abs(y[mask]-p[mask]).mean() if mask.any() else None))
    with (OUT/"reward_check.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()
