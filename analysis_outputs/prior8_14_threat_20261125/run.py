"""Score chronological 15-step prior rollouts; evaluate single-point and joint protection."""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"prior3_threat_20261125"))
from threat import inputs,write,w1,advantage_truncation_score,build_truncation_mask
from check_neighbors import load_policy,KEYS


@torch.inference_mode()
def evaluate(i,model,episodes,data,replay_extra=None):
    a,_=load_policy(Path(model["run"]))
    rssm=a.rssm
    assert a.imag_horizon==15 and a.dynamic_trunc_min_horizon==8 and a.dynamic_trunc_bypass_prob==.05
    k=float(a.trunc_kappa.value)
    torch.manual_seed(56789)
    s,d=rssm.initial(32)
    embed=torch.cat([a.encoder({key:data[key][t:t+32] for key in KEYS}) for t in range(0,501,32)])
    starts=[];dets=[];postbank=[];labels=[]
    for t in range(501):
        s,d,_=rssm.obs_step(s,d,data["action"][t],embed[t],data["is_first"][t])
        if t%5==0 and t<=485:
            starts.append(s);dets.append(d)
        if t%5==3:postbank.append(d)
        dist=a.reward(rssm.get_feat(s,d))
        y=data["reward"][t]
        labels.append((y>=1)&(y-dist.mode().flatten()>=.1)&(-dist.log_prob(y[:,None])>1))
    labels=torch.stack(labels)
    bank_target=labels[torch.arange(4,500,5)].flatten()
    gen=torch.Generator().manual_seed(37)
    ep=torch.arange(32).repeat(100)
    folds=torch.tensor([int(e["reset_seed"])-31001 for e in episodes])
    banks=[]
    index_rows=[]
    for test in range(4):
        base=bank_target&(folds[ep]!=test)&(folds[ep]!=(test+1)%4)
        for excluded in (None,*range(8)):
            ok=base if excluded is None else base&(ep//4!=excluded)
            picks=[]
            for e in range(32):
                choices=(ok&(ep==e)).nonzero().flatten()
                picks.extend(choices[torch.randperm(len(choices),generator=gen)[:8]].tolist())
            if excluded is None:
                banks.append(F.normalize(torch.cat(postbank)[picks]))
                index_rows.append(len(picks))
    with (OUT.parent/"prior3_ckpts_20261125"/f"run_{i:02d}.csv").open() as f:
        assert [int(r["n_bank"]) for r in csv.DictReader(f) if r["source"]=="all"]==index_rows
    st=torch.arange(0,486,5).repeat_interleave(32)
    ep=torch.arange(32).repeat(98)
    targets=labels[st[:,None]+torch.arange(1,16),ep[:,None]]
    pairs=(list(itertools.combinations(range(len(a.value)),2)) if a.adv_scale is not None and not a.mixed_value_ensemble else [(0,1)])
    raw_parts=[];dist_parts=[];score_parts=[]
    early_dist_parts=[]
    torch.manual_seed(182)
    for idx in torch.arange(len(ep)).split(32):
        s=starts[int(idx[0])//32]; d=dets[int(idx[0])//32]
        trajectory=[rssm.get_feat(s,d)]
        for j in range(15):
            action=data["action"][st[idx]+j+1,ep[idx]]
            s,d=rssm.img_step(s,d,action)
            trajectory.append(rssm.get_feat(s,d))
        feat=torch.stack(trajectory,dim=1)
        q=F.normalize(feat[:,8:15,rssm.flat_stoch:],dim=-1)
        ds=[]
        for bank in banks:
            sq=(2-2*(q@bank.T)).clamp_min(0)
            ds.append(sq.topk(3,largest=False).values.mean(-1).sqrt())
        dist_parts.append(torch.stack(ds,-1))
        if replay_extra is not None:
            start_q=F.normalize(feat[:,:8,rssm.flat_stoch:],dim=-1)
            early_dist_parts.append(torch.stack([
                (2-2*(start_q@bank.T)).clamp_min(0).topk(3,largest=False).values.mean(-1).sqrt()
                for bank in banks],dim=-1))
        dists=[h(feat) for h in a.value]
        raw=w1(a,dists)
        raw_parts.append(raw.squeeze(-1))
        if a.adv_scale is None:
            score_parts.append(raw.squeeze(-1)[None])
            continue
        vals=torch.stack([p.mode() for p in dists])
        reward=a._frozen_reward(feat).mode()
        cont=a._frozen_cont(feat).mean
        scores=[]
        for left,right in pairs:
            v=(vals[left]+vals[right])/2
            ret=a._lambda_return(torch.zeros_like(cont),1-cont,reward,v,v,1-1/a.horizon,a.lamb)
            adv=(ret-v[:,:-1])/a.adv_scale.value.clamp_min(a.adv_scale.eps)
            scores.append(advantage_truncation_score(raw,adv,mode=a.adv_trunc_mode,max_factor=a.adv_trunc_max_factor).squeeze(-1))
        score_parts.append(torch.stack(scores))
    raw=torch.cat(raw_parts)
    distances=torch.cat(dist_parts); scores=torch.cat(score_parts,dim=1)
    assert torch.isfinite(raw).all() and torch.isfinite(scores).all()
    hits=torch.zeros_like(targets)
    radii=[]
    for j in range(8,15):
        for test in range(4):
            dd=distances[:,j-8,test]
            cal=(folds[ep]==(test+1)%4)&~targets[:,j]
            held=folds[ep]==test
            rho=dd[cal].quantile(.05)
            hits[:,j]|=held&(dd<=rho)
            radii.append(dict(depth=j,fold=test,n_bank=index_rows[test],radius=float(rho),test_n=int(held.sum())))
    def mask(sc):
        return build_truncation_mask(sc.reshape(-1,15,1),k,8).reshape_as(sc)
    base=mask(scores)
    assert base[:,:,:8].all()
    mild_all=mask(torch.where(hits,scores/1.25,scores))
    free_all=mask(torch.where(hits,0.,scores))
    assert (free_all>=mild_all).all() and (mild_all>=base).all()
    count=lambda x:float(x.sum())/len(pairs)
    rows=[]
    for j in range(8,15):
        tp=hits[:,j]&targets[:,j]
        earlier=(scores[:,:,:j]>k).any(-1)
        first=~earlier&(scores[:,:,j]>k)
        lost=~base[:,:,j]
        assert torch.equal(lost,first|earlier)
        mild=first&(scores[:,:,j]/1.25<=k)
        changed=scores.clone();changed[:,:,j]/=1.25
        assert torch.equal(mask(changed)[:,:,j]&lost,mild)
        rescued=mild_all[:,:,j]&lost
        row=dict(run=model["run"],eval=model["eval"],depth=j,tested=len(tp),targets=int(targets[:,j].sum()),
                 hits=int(hits[:,j].sum()),tp=int(tp.sum()),raw_cross=int((tp&(raw[:,j]>k)).sum()),
                 score_cross=count(tp&(scores[:,:,j]>k)),kept=count(tp&~lost),lost=count(tp&lost),
                 earlier=count(tp&earlier),first=count(tp&first),single_mild=count(tp&mild),
                 joint_mild=count(tp&rescued),joint_free=count(tp&free_all[:,:,j]&lost),
                 added_positions=count(rescued),added_target_all=count(rescued&targets[:,j]),
                 all_targets_lost=count(lost&targets[:,j]),all_positions_lost=count(lost))
        assert abs(row["tp"]-row["kept"]-row["lost"])<1e-6
        assert abs(row["lost"]-row["earlier"]-row["first"])<1e-6
        rows.append(row)
    if replay_extra is not None:
        replay_extra(i,model,scores,k,hits,targets,folds[ep],torch.cat(early_dist_parts),rows,radii)
        return
    write(OUT/f"fold_radius_{i:02d}.csv",radii)
    write(OUT/f"run_{i:02d}.csv",rows)
    print(i,model["run"],"TP / lost / first / mild",*[round(sum(r[k] for r in rows),1) for k in ("tp","lost","first","single_mild")],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--part",type=int,required=True);args=p.parse_args()
    torch.set_num_threads(1)
    models,episodes,data=inputs()
    selected=[r for r in models if "_eps0.05_recoff_" in r["method"] and r["run"].endswith("_1122")]
    assert len(selected)==12
    for i,r in enumerate(selected):
        if i%3==args.part:evaluate(i,r,episodes,data)
