"""Render world-aligned MuJoCo capsule skeletons from decoded proprio positions, plus training curves."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from decode import Kinematics, OUT

SOURCES=("cc_good","cq_good")
MODELS=("truth","cc_low","cc_good","cq_good")
LABELS=("Observed","CC · seed 1 · eval 0.00054","CC · seed 42 · eval 202.6","CQ · seed 1 · eval 225.9")
COLORS=("#253b4a","#b44833","#00786f","#405fa2")
GEOMS=("torso","nose","pelvis","thigh","calf","foot")


def select(traj):
    returns=traj["reward"].sum(0)
    good=np.flatnonzero(returns>=100)
    slot=good[np.argsort(returns[good],kind="stable")[(len(good)-1)//2]]
    high=traj["reward"][:,slot]>=1
    edges=np.diff(np.r_[False,high,False].astype(int))
    starts,ends=np.flatnonzero(edges==1),np.flatnonzero(edges==-1)
    j=np.argmax(ends-starts)
    center=(starts[j]+ends[j]-1)//2
    frames=np.linspace(starts[j],ends[j]-1,3).round().astype(int)
    return slot,frames,center


def poses(kin,p,v):
    kin.set_state(p,v)
    segments=[]
    for name in GEOMS:
        i=kin.model.geom(name).id
        pos=kin.data.geom_xpos[i]
        axis=kin.data.geom_xmat[i].reshape(3,3)[:,2]*kin.model.geom_size[i,1]
        segments.append(np.stack(((pos-axis)[[0,2]],(pos+axis)[[0,2]])))
    return np.asarray(segments)


def load():
    kin=Kinematics()
    data={}
    for src in SOURCES:
        with np.load(OUT/f"trajectory_{src}.npz") as z:
            traj=dict(z)
        slot,frames,center=select(traj)
        rows=[]
        for model in MODELS:
            if model=="truth":
                p,v,hv=traj["position"][1:],traj["velocity"][1:],traj["last_hvr"][:,:,:2]
            else:
                with np.load(OUT/f"decode_{model}_on_{src}.npz") as pred:
                    p,v,hv=pred["position"],pred["velocity"],pred["hv"]
            rows.append((np.stack([poses(kin,q,dq) for q,dq in zip(p[:,slot],v[:,slot])]),hv[:,slot]))
        data[src]=dict(rows=rows,frames=frames,center=center,slot=slot,rewards=traj["reward"][:,slot])
    return data


def draw_segments(ax,segs,color,width,alpha=1):
    for xy in segs:
        ax.plot(xy[:,0],xy[:,1],color=color,lw=width,solid_capstyle="round",alpha=alpha)


def filmstrip(data):
    fig,axes=plt.subplots(4,6,figsize=(12,8))
    all_points=np.concatenate([segs[entry["frames"]].reshape(-1,2) for entry in data.values()
                               for segs,_ in entry["rows"]],axis=0)
    bound=max(1.0,np.abs(all_points[:,0]).max()+.08)
    bottom=min(-.12,all_points[:,1].min()-.10)
    top=max(1.25,all_points[:,1].max()+.10)
    for j,src in enumerate(SOURCES):
        entry=data[src]
        for col,t in enumerate(entry["frames"]):
            for row,(segs,hv) in enumerate(entry["rows"]):
                ax=axes[row,col+3*j]
                ax.axhline(0,color="#acb3b7",ls="--",lw=.8)
                ax.set(xlim=(-bound,bound),ylim=(bottom,top),aspect="equal",xticks=[],yticks=[])
                if row:
                    draw_segments(ax,entry["rows"][0][0][t],"#adb8bc",4)
                draw_segments(ax,segs[t],COLORS[row],2.7)
                ax.set_xlabel(f"h {hv[t,0]:.2f} m · v {hv[t,1]:.2f} m/s",fontsize=8)
                ax.spines[:].set_visible(False)
                if row==0:
                    short="CC" if j==0 else "CQ"
                    ax.set_title(f"{short} step {t+1}\nr = {entry['rewards'][t]:.2f}",fontsize=10)
                if col==0 and j==0:
                    ax.set_ylabel(LABELS[row],fontsize=9)
    fig.subplots_adjust(wspace=.08,hspace=.12,top=.90,bottom=.07,left=.055,right=.985)
    fig.suptitle("High-reward Hopper poses reconstructed from observed trajectories",fontsize=16)
    fig.text(.5,.025,"Gray overlay: observed pose. Each panel uses the same world axes; global horizontal position is fixed.",ha="center",fontsize=10)
    fig.savefig(OUT/"high_reward_poses.png",dpi=160)
    plt.close(fig)


def animation(data):
    fontdir=Path("/usr/share/fonts/truetype/dejavu")
    title=ImageFont.truetype(str(fontdir/"DejaVuSans-Bold.ttf"),16)
    small=ImageFont.truetype(str(fontdir/"DejaVuSans.ttf"),13)
    frames=[]
    center=data["cc_good"]["center"]
    start=int(np.clip(center-25,0,449))
    entry=data["cc_good"]
    for t in range(start,start+51):
        frame=Image.new("RGB",(960,310),"white")
        d=ImageDraw.Draw(frame)
        d.text((12,10),f"CC trajectory · reset seed {entry['slot']+1} · step {t+1} · actual reward {entry['rewards'][t]:.2f}",font=title,fill="#253b4a")
        for j,(segs,hv) in enumerate(entry["rows"]):
            dx=240*j
            def xy(a):
                return (round(dx+120+94*a[0]),round(235-94*a[1]))
            d.text((dx+8,42),LABELS[j],font=small,fill=COLORS[j])
            d.line([(dx+5,235),(dx+235,235)],fill="#b9bec3",width=1)
            if j:
                for seg in entry["rows"][0][0][t]:
                    d.line([xy(a) for a in seg],fill="#c3cccf",width=5)
            for seg in segs[t]:
                d.line([xy(a) for a in seg],fill=COLORS[j],width=4)
            d.text((dx+6,282),f"h {hv[t,0]:.2f} m   v {hv[t,1]:.2f} m/s",font=small,fill="#253b4a")
        frames.append(frame)
    frames[0].save(OUT/"cc_hop_motion.gif",save_all=True,append_images=frames[1:],duration=95,loop=0,optimize=True)


def chart():
    with (OUT/"training_windows.csv").open() as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    for ax,key in zip(axes,("position","velocity","touch")):
        for low,color,label in [(True,COLORS[1],"Final eval <1"),(False,COLORS[2],"Final eval ≥1")]:
            out=[]
            for lo in range(0,500000,100000):
                vals=[float(r[key]) for r in rows if int(r["start"])==lo and (float(r["final_eval"])<1)==low]
                out.append(np.percentile(vals,[25,50,75]))
            l,m,h=np.array(out).T
            x=[50,150,250,350,455]
            ax.fill_between(x,l,h,color=color,alpha=.14,linewidth=0)
            ax.plot(x,m,marker=".",color=color,label=f"{label} (n={len(vals)})")
        ax.set(title=key.capitalize(),xlabel="Environment steps (thousands)")
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Replay reconstruction loss")
    axes[-1].legend(frameon=False,fontsize=9)
    fig.savefig(OUT/"replay_reconstruction_loss.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    chart()
    data=load()
    filmstrip(data)
    animation(data)
    for src,e in data.items():
        print(src,"reset",e["slot"]+1,"episode return",e["rewards"].sum(),"decision steps",e["frames"]+1)
