"""Action-free retrieval from full RSSM features. Actions only advance the dynamics."""
import csv
from pathlib import Path
import torch
import torch.nn.functional as F

from check_neighbors import inputs, load_policy, OUT, KEYS


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    models,episodes,data=inputs()
    path=next(r["run"] for r in models if "CC_eps0.05_recoff_wasser_symlog_advpositive_only_f64_H15/" in r["run"] and "_s1_1122" in r["run"])
    agent,_=load_policy(Path(path))
    rssm=agent.rssm
    torch.manual_seed(56789)
    s,d=rssm.initial(32)
    embed=torch.cat([agent.encoder({k:data[k][i:i+32] for k in KEYS}) for i in range(0,501,32)])
    ss,dd,targets,errors=[],[],[],[]
    for i in range(501):
        s,d,_=rssm.obs_step(s,d,data["action"][i],embed[i],data["is_first"][i])
        ss.append(s);dd.append(d)
        dist=agent.reward(rssm.get_feat(s,d))
        y=data["reward"][i]
        err=y-dist.mode().squeeze(-1)
        targets.append((y>=1)&(err>=.1)&(-dist.log_prob(y[:,None])>1))
        errors.append(err)
    ss,dd=torch.stack(ss),torch.stack(dd)
    target,error=torch.stack(targets),torch.stack(errors)
    def norm(s,d):
        return F.normalize(rssm.get_feat(s,d).flatten(0,1),dim=-1)
    # One representative per uninterrupted target segment per episode.
    representatives=[]
    for ep in range(32):
        hit=target[1:,ep].long()
        edges=torch.diff(hit,prepend=torch.zeros(1,dtype=torch.long),append=torch.zeros(1,dtype=torch.long))
        for a,b in zip((edges==1).nonzero().flatten().tolist(),(edges==-1).nonzero().flatten().tolist()):
            i=a+1+int(error[a+1:b+1,ep].argmax())
            representatives.append((i,ep))
    step,episode=torch.tensor(representatives).T
    before=F.normalize(rssm.get_feat(ss[step-1,episode],dd[step-1,episode]))
    after=F.normalize(rssm.get_feat(ss[step,episode],dd[step,episode]))
    t=torch.arange(3,500,5)
    y=target[t+1].flatten()
    env=torch.arange(32).repeat(len(t))
    # Use actual actions, with no new observations in the simulated interval.
    s,d=ss[t-3].flatten(0,1),dd[t-3].flatten(0,1)
    torch.manual_seed(182)
    for j in (-2,-1,0,1):
        if j==1:
            prior_before=F.normalize(rssm.get_feat(s,d))
        act=data["action"][t+j].flatten(0,1)
        out=[rssm.img_step(sb,db,ab) for sb,db,ab in zip(s.split(64),d.split(64),act.split(64))]
        s=torch.cat([x[0] for x in out]);d=torch.cat([x[1] for x in out])
    prior_after=F.normalize(rssm.get_feat(s,d))
    seeds=torch.tensor([int(e["reset_seed"])-31001 for e in episodes])
    rows=[]
    for depth,left,right in ((0,norm(ss[t],dd[t]),norm(ss[t+1],dd[t+1])),(3,prior_before,prior_after)):
        dl=(1-left@before.T).clamp_min(0);dr=(1-right@after.T).clamp_min(0)
        for fold in range(4):
            cal=(fold+1)%4
            for pol in range(8):
                bank=(seeds[episode]!=fold)&(seeds[episode]!=cal)&(episode//4!=pol)
                cal_neg=(seeds[env]==cal)&(env//4!=pol)&~y
                test=(seeds[env]==fold)&(env//4==pol)
                assert bank.any() and cal_neg.any()
                for label,D in (("arrival",dr),("ordered_pair",torch.maximum(dl,dr))):
                    near=D[:,bank].min(1).values
                    hit=test&(near<=near[cal_neg].quantile(.05))
                    rows.append(dict(depth=depth,key=label,fold=fold,policy=pol,bank=int(bank.sum()),
                                     n=int(test.sum()),positive=int((y&test).sum()),hits=int(hit.sum()),tp=int((hit&y).sum())))
    with (OUT/"feature_pair_neighbors.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for depth in (0,3):
        for key in ("arrival","ordered_pair"):
            b=[r for r in rows if (r["depth"],r["key"])==(depth,key)]
            print(depth,key,*[sum(r[k] for r in b) for k in ("n","positive","hits","tp")],flush=True)


if __name__=="__main__":
    main()
