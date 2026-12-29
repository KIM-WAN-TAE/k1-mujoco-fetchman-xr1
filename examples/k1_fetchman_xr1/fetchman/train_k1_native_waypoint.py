"""Supervise the actual geometric targets from verified K1 runs, not realized displacements."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_near_table_fetchman import PHASES, FrozenDINO, embed_data, write

ARCH="k1_native_waypoint_heading_stage_v1"
N_STAGES=len(PHASES)
ROUTE_N=4
POS_SCALE=2.0

def to_yaw(q):
    w,x,y,z=q[...,3:7].T
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))

def wrap(yaw):
    return np.arctan2(np.sin(yaw),np.cos(yaw))

def local(point,xy,yaw):
    diff=np.array(point)-np.array(xy)
    c,s=np.cos(yaw),np.sin(yaw)
    return np.stack((c*diff[...,0]+s*diff[...,1],-s*diff[...,0]+c*diff[...,1]),axis=-1)

def load_labels(source,data,episode,native_stages=False,turn_ramp=False,physical_done=False):
    ep=source/f"episode_{episode:03d}"/"independent_replay"
    info=json.loads((ep/"report.json").read_text())
    assert info["accepted"] and info["exact_approach_state"] and all(info["exact_handoff_and_placement"].values())
    report=info["replayed_trial"]; h=report["handoff"]; carry=h["records"]["carry"]
    with np.load(next(ep.glob("replayed-predicted-approach-*.npz")),allow_pickle=False) as z:
        trace=z["trace"].copy()
    with np.load(data/f"episode_{episode:03d}"/"supervision.npz",allow_pickle=False) as z:
        time=z["time"][::2]; phase=z["phase"][::2]; q=z["reference_qpos"][::2]; raw=z["source_tick"][::2]
    if native_stages:
        # The previous final 0.64 s window was not the actual native transition.
        # When a separate precision step ran, use its actual controller-stage boundary.
        # When the controller reused the already settled stance, there is no ALIGN phase.
        moving = np.isin(phase,(3,4))
        phase[moving]=3
        final=carry["direct_phases"][-1]
        if final["phase"]!="settled_existing_placement_stance":
            phase[moving & (time>=final["start"]["time_s"]-1.e-7)]=4
    if physical_done:
        with np.load(next(ep.glob("handoff-*.npz")),allow_pickle=False) as z:
            replay=z["trace"]
        # Teacher-only contacts define release. These columns are never passed to the policy.
        released=(replay[:,1]==3)&(replay[:,9]==0)&(replay[:,11]>0)&(replay[:,16]<12.)
        last_bad=np.flatnonzero(~released)
        start=last_bad[-1]+1 if len(last_bad) else 0
        assert len(replay)-start>=20,(episode,start,len(replay))
        done_at=replay[start,0]+.34
        phase[phase==6]=5
        phase[(phase==5)&(time>=done_at-1.e-7)]=6
    yaw=to_yaw(q); xy=q[:,:2]
    change=np.r_[0,np.flatnonzero(np.linalg.norm(np.diff(trace[:,7:9],axis=0),axis=1)>1.e-7)+1]
    assert len(change)==ROUTE_N,(episode,change)
    path=trace[change,7:9]
    route=local(path[None,:,:],xy[:,None,:],yaw[:,None])
    target=xy.copy()
    heading=yaw.copy()
    terminal=np.full(len(time),np.deg2rad(h["predicted_dock_heading_deg"]))
    segment=np.zeros(len(time),np.int64)
    carry_phase=np.full(len(time),-1,np.int64)
    valid=np.isin(phase,(0,1,3,4))
    approach=phase==0
    alignment=phase==1
    row=np.minimum(raw[approach]+1,len(trace)-1)
    # The teacher trace logs goals from the pre-step state. The images are from the
    # previous post-step state, so row k+1 is the matching command, not row k.
    before_last=row<len(trace)-1
    assert np.allclose(q[approach,:2][before_last],trace[row[before_last],1:3],atol=1.e-9,rtol=0)
    target[approach]=trace[row,7:9]
    heading[approach]=trace[row,3]+trace[row,6]
    segment[approach]=np.searchsorted(change,row,side="right")-1
    target[alignment]=h["predicted_dock_xy_m"]
    heading[alignment]=terminal[alignment]
    loaded=np.isin(phase,(3,4))
    final_goal=np.asarray(carry["direct_place_xy_m"])
    final_yaw=np.deg2rad(carry["target_facing_deg"])
    first=carry["direct_phases"][0]
    target[loaded]=first["goal_xy_m"]
    heading[loaded]=np.deg2rad(first["start"]["yaw_deg"])
    terminal[loaded]=final_yaw
    carry_phase[loaded]=0
    for sub,row in enumerate(carry["direct_phases"]):
        assert sub<3,(episode,row)
        after=loaded & (time>=row["start"]["time_s"]-1.e-7)
        if sub==0:
            target[after]=row["goal_xy_m"]
        elif sub==1:
            target[after]=row["start"]["xy_m"]  # pivot anchor is the recorded pre-turn stance
            end_yaw=np.deg2rad(row["goal_yaw_deg"])
            if turn_ramp and "pivot-steps" not in h["profile"]:
                start=np.deg2rad(row["start"]["yaw_deg"])
                u=np.clip((time[after]-row["start"]["time_s"])/4.,0.,1.)
                heading[after]=start+wrap(end_yaw-start)*u*u*(3.-2.*u)
            else:
                heading[after]=end_yaw
        else:
            target[after]=row.get("goal_xy_m",final_goal)
            heading[after]=final_yaw
        carry_phase[after]=sub
    local_yaw=wrap(heading-yaw)
    dock_yaw=wrap(terminal-yaw)
    result=dict(goal=local(target,xy,yaw).astype(np.float32),yaw=local_yaw.astype(np.float32),
        dock_yaw=dock_yaw.astype(np.float32),valid=valid,route=route.astype(np.float32),segment=segment,
        carry_phase=carry_phase,time=time,phase=phase.astype(np.int64),
        base_xy=xy.astype(np.float32),base_yaw=yaw.astype(np.float32))
    assert all(np.isfinite(v).all() for v in result.values())
    return result

class NativeWaypointHead(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.image=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,48),nn.GELU())
        self.core=nn.Sequential(nn.LayerNorm(2*13*48+28),nn.Linear(2*13*48+28,256),
            nn.GELU(),nn.Dropout(.06),nn.Linear(256,192),nn.LayerNorm(192),nn.GELU())
        self.goal=nn.Linear(192,2)
        self.yaw=nn.Linear(192,2)
        self.route=nn.Linear(192,ROUTE_N*2)
        self.final_yaw=nn.Linear(192,2)
        self.phase=nn.Linear(192,N_STAGES)
        self.segment=nn.Linear(192,ROUTE_N)
        self.carry=nn.Linear(192,3)
        self.register_buffer("mean",torch.zeros(28))
        self.register_buffer("std",torch.ones(28))

    def forward(self,visual,prop):
        x=self.image(visual.float()).flatten(1)
        x=self.core(torch.cat((x,((prop-self.mean)/self.std).clamp(-7,7)),dim=-1))
        return self.goal(x),self.yaw(x),self.route(x).reshape(-1,ROUTE_N,2),self.final_yaw(x),self.phase(x),self.segment(x),self.carry(x)

def angle_loss(y,yaw):
    truth=torch.stack((yaw.cos(),yaw.sin()),dim=1)
    return F.smooth_l1_loss(y.float(),truth,beta=.10)+.3*(1-F.cosine_similarity(y.float(),truth).mean())

def body_route_to_world(route, xy, yaw):
    z=route.float()*POS_SCALE
    c=yaw.cos()[:,None];s=yaw.sin()[:,None]
    return xy[:,None,:]+torch.stack((c*z[:,:,0]-s*z[:,:,1],s*z[:,:,0]+c*z[:,:,1]),dim=-1)

def pred_heading(vector):
    return torch.atan2(vector[:,1].float(),vector[:,0].float())

def shelf_error_world(route,truth,base_yaw):
    d=route.float()*POS_SCALE-truth
    c,s=base_yaw.cos(),base_yaw.sin()
    return torch.stack((c*d[:,0]-s*d[:,1],s*d[:,0]+c*d[:,1]),dim=-1)

@torch.inference_mode()
def evaluate(model,d,dock_focus=0.):
    model.eval()
    groups=[]
    for ix in torch.arange(len(d["phase"]),device=d["phase"].device).split(256):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            groups.append(model(d["vision"][ix],d["prop"][ix]))
    g,y,r,dy,p,s,l=(torch.cat(x).float() for x in zip(*groups,strict=True))
    phase=p.argmax(1)
    error=(g*POS_SCALE-d["goal"]).norm(dim=-1)
    deg=torch.rad2deg(torch.atan2((pred_heading(y)-d["yaw"]).sin(),(pred_heading(y)-d["yaw"]).cos()).abs())
    fd=pred_heading(dy)-d["dock_yaw"]
    fd=torch.rad2deg(torch.atan2(fd.sin(),fd.cos()).abs())
    appearance={}
    for i,key in enumerate(PHASES):
        mask=d["phase"]==i
        val=mask&d["valid"]
        appearance[key]=dict(rows=int(mask.sum()),recall=float((phase[mask]==i).float().mean()) if mask.any() else None,
            waypoint_mae_m=float(error[val].mean()) if val.any() else None,
            heading_mae_deg=float(deg[val].mean()) if val.any() else None)
    walk=d["phase"]==0
    valid=d["valid"]
    phase_recall=float(np.mean([x["recall"] for x in appearance.values() if x["recall"] is not None]))
    route=(r[walk]*POS_SCALE-d["route"][walk]).norm(dim=-1)
    cost=float(error[valid].mean())+.002*float(deg[valid].mean())+.16*(1-phase_recall)+.32*float(route.mean())
    shelf=shelf_error_world(r[:,-1],d["route"][:,-1],d["base_yaw"])
    approach_near=walk & (d["route"][:,-1].norm(dim=-1)<1.05)
    start=torch.zeros_like(walk)
    for eid in d["episode"].unique():
        same=d["episode"]==eid
        start|=walk&same&(d["time"]-d["time"][same][0]<.35)
    near_lateral=float(shelf[approach_near,1].abs().mean()) if approach_near.any() else None
    start_lateral=float(shelf[start,1].abs().mean()) if start.any() else None
    if dock_focus:
        cost+=.60*(near_lateral or 0.)+.40*(start_lateral or 0.)
    timings={}
    for eid in d["episode"].unique():
        mask=d["episode"]==eid
        ts=d["time"][mask]; ref=d["phase"][mask]; guesses=phase[mask]; entries={}
        for i,name in enumerate(PHASES[1:],1):
            truth=torch.nonzero(ref==i).flatten()
            if not len(truth):
                continue
            found=torch.nonzero((guesses[1:]==i)&(guesses[:-1]==i)).flatten()
            delta=float(ts[found[0]+1]-ts[truth[0]]) if len(found) else None
            entries[name]=delta
            if i in (1,4,5):
                cost+=.008*(2. if delta is None else min(2.,max(0.,abs(delta)-.24)))
        timings[str(int(eid))]=entries
    return dict(cost=cost,by_stage=appearance,balanced_phase_recall=phase_recall,
        approach_route_mae_m=float(route.mean()),approach_final_goal_mae_m=float(route[:,-1].mean()),
        approach_near_dock_lateral_mae_m=near_lateral,approach_initial_dock_lateral_mae_m=start_lateral,
        native_dock_yaw_mae_deg=float(fd[walk].mean()),two_sample_first_signal_delta_s=timings,
        route_segment_accuracy=float((s[walk].argmax(1)==d["segment"][walk]).float().mean()),
        carry_stage_accuracy=float((l[d["carry_phase"]>=0].argmax(1)==d["carry_phase"][d["carry_phase"]>=0]).float().mean()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("dataset","source","encoder","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--native-stages",action="store_true")
    p.add_argument("--turn-ramp",action="store_true")
    p.add_argument("--physical-done",action="store_true")
    p.add_argument("--warm-start",type=Path)
    p.add_argument("--recovery",type=Path)
    p.add_argument("--balance-release",action="store_true")
    p.add_argument("--route-consistency",action="store_true")
    p.add_argument("--milestone-every",type=int,default=600)
    p.add_argument("--vision-cache",type=Path)
    p.add_argument("--dock-focus",type=float,default=0.,help="extra geometric supervision at the initial and near-shelf views")
    p.add_argument("--seed",type=int,default=8623)
    a=p.parse_args()
    assert a.steps>=150 and torch.cuda.is_available()
    torch.manual_seed(a.seed);torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    a.out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((a.dataset/"dataset.json").read_text())
    labels={row["id"]:load_labels(a.source,a.dataset,row["id"],a.native_stages,a.turn_ramp,a.physical_done) for row in meta["episodes"]}
    print("Validated command alignment for episodes",list(labels),flush=True)
    encoder=FrozenDINO(a.encoder).cuda()
    cache_namespace=None
    if a.vision_cache:
        digest=hashlib.sha256()
        digest.update(b"frozen-dino-spatial-v1")
        for f in sorted(a.encoder.iterdir()):
            stat=f.stat()
            digest.update(repr((f.name,stat.st_size,stat.st_mtime_ns)).encode())
        cache_namespace=digest.hexdigest()
    buffers=embed_data(a.dataset,encoder,meta,cache=a.vision_cache,cache_namespace=cache_namespace)
    dim=encoder.dim
    recovery=None
    if a.recovery:
        with np.load(a.recovery,allow_pickle=False) as r:
            assert all(meta["split"][str(int(i))]=="fit" for i in np.unique(r["episode"]))
            recovery={k:torch.from_numpy(r[k]).cuda() for k in r.files if k not in ("rgb","previous")}
            vision=[]
            with torch.no_grad():
                for i in range(0,len(r["phase"]),64):
                    images=[torch.from_numpy(r[k][i:i+64]).cuda().permute(0,3,1,2) for k in ("rgb","previous")]
                    vision.append(torch.stack([encoder(x).half() for x in images],dim=1))
            recovery["vision"]=torch.cat(vision,dim=0)
            recovery["valid"]=torch.isin(recovery["phase"],torch.tensor([0,1,3,4],device="cuda"))
            recovery["carry_phase"]=torch.full_like(recovery["phase"],-1)
            recovery["time"]=torch.zeros_like(recovery["phase"],dtype=torch.float64)
            recovery["base_xy"]=torch.zeros((len(recovery["phase"]),2),device="cuda")
            recovery["base_yaw"]=torch.zeros(len(recovery["phase"]),device="cuda")
    del encoder
    for k,d in buffers.items():
        ids=d["episode"].unique().tolist()
        all_labels={key:torch.cat([torch.as_tensor(labels[ep][key]) for ep in ids],dim=0)
                    for key in labels[ids[0]]}
        assert torch.equal(d["time"],all_labels["time"])
        if not a.native_stages and not a.physical_done:
            assert torch.equal(d["phase"],all_labels["phase"])
        for old in ("chunk","stop"):
            d.pop(old)
        d.update(all_labels)
        buffers[k]={name:v.cuda() for name,v in d.items()}
    fit,val,test=(buffers[s] for s in ("fit","validation","test"))
    nominal_rows=len(fit["phase"])
    if recovery is not None:
        assert set(recovery)==set(fit)
        fit={k:torch.cat((fit[k],recovery[k])) for k in fit}

    model=NativeWaypointHead(dim).cuda()
    if a.warm_start:
        prior=torch.load(a.warm_start,map_location="cpu",weights_only=True,mmap=True)
        assert prior["architecture"]==ARCH and prior["dim"]==dim
        model.load_state_dict(prior["state_dict"],strict=True)
    else:
        model.mean.copy_(fit["prop"].mean(0));model.std.copy_(fit["prop"].std(0).clamp_min(.035))
    cfg=dict(architecture=ARCH,visual_encoder=str(a.encoder),encoder_frozen=True,dim=dim,steps=a.steps,
        native_stages=a.native_stages,turn_ramp=a.turn_ramp,physical_done=a.physical_done,balance_release=a.balance_release,route_consistency=a.route_consistency,warm_start=str(a.warm_start) if a.warm_start else None,
        recovery_rows=len(fit["phase"])-nominal_rows,dock_focus=a.dock_focus,seed=a.seed,split=meta["split"],fit_episodes=fit["episode"].unique().tolist(),source=str(a.source),
        label_source="collector target XY and requested heading; precision and carry targets from verified controller reports",
        inputs=["head RGB","head RGB 0.32 s ago","joint angles","base angular velocity","foot support"],
        outputs=["body-frame target waypoint","body-frame desired yaw","task phase","approach route","dock yaw","carry subphase"],
        trained_parameters=sum(z.numel() for z in model.parameters()))
    write(a.out/"config.json",cfg)
    opt=torch.optim.AdamW(model.parameters(),lr=1.3e-4 if a.warm_start else 2.5e-4,weight_decay=.018)
    counts=fit["phase"].bincount(minlength=N_STAGES).clamp_min(1)
    weights=(counts.float().mean()/counts[fit["phase"]]).pow(.57)
    if a.native_stages:
        weights*=torch.where(fit["phase"]==4,1.35,1.)
    if a.turn_ramp:
        weights*=torch.where((fit["carry_phase"]==1)&(fit["phase"]==3),1.55,1.)
    if recovery is not None:
        weights[nominal_rows:]*=3.2
    if a.balance_release:
        weights*=torch.where(fit["phase"]==6,1.45,1.)
    if a.dock_focus:
        nominal=torch.arange(len(weights),device=weights.device)<nominal_rows
        begins=torch.zeros_like(nominal)
        for eid in fit["episode"][:nominal_rows].unique():
            same=(fit["episode"]==eid)&nominal
            begins|=same&(fit["time"]-fit["time"][same][0]<.40)
        near=(fit["route"][:,-1].norm(dim=-1)<1.05)
        # Initial corners must be predicted even before the shelf is close.
        # Near the shelf use stronger side-to-side supervision from the actual command.
        focus_nominal=nominal&(fit["phase"]==0)&(near|begins)
        weights*=torch.where(focus_nominal,1.+.55*a.dock_focus,1.)
    best=float("inf")
    def log(d):
        line=json.dumps(d,allow_nan=False); print(line,flush=True)
        with (a.out/"metrics.jsonl").open("a") as f:
            f.write(line+"\n")
    if a.warm_start:
        log(dict(step=0,kind="baseline_on_this_label_schema",**evaluate(model,val,a.dock_focus)))
    for step in range(1,a.steps+1):
        model.train()
        ii=torch.multinomial(weights,128,replacement=True)
        d={k:v[ii] for k,v in fit.items()}
        mask=d["valid"]
        app=d["phase"]==0
        carry=d["carry_phase"]>=0
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            prop=d["prop"].clone()
            prop[:,:23]+=.005*torch.randn_like(prop[:,:23])
            g,y,r,dy,p,s,c=model(d["vision"],prop)
            loss=2.4*F.smooth_l1_loss(g[mask],d["goal"][mask]/POS_SCALE,beta=.045)
            loss+=1.15*angle_loss(y[mask],d["yaw"][mask])
            turn=(d["carry_phase"]==1)&mask
            if a.turn_ramp and turn.any():
                loss+=.35*angle_loss(y[turn],d["yaw"][turn])
            loss+=2.50*F.smooth_l1_loss(r[app],d["route"][app]/POS_SCALE,beta=.045)
            if a.dock_focus:
                target=focus_nominal[ii]
                if target.any():
                    diff=shelf_error_world(r[target,-1],d["route"][target,-1],d["base_yaw"][target])
                    loss+=a.dock_focus*F.smooth_l1_loss(diff[:,1],torch.zeros_like(diff[:,1]),beta=.04)
            loss+=.65*angle_loss(dy[mask],d["dock_yaw"][mask])
            loss+=.72*F.cross_entropy(p,d["phase"])+.20*F.cross_entropy(s[app],d["segment"][app])
            loss+=.16*F.cross_entropy(c[carry],d["carry_phase"][carry])
            if a.route_consistency:
                candidates=(ii+3).clamp(max=nominal_rows-1)
                eligible=app&(ii+3<nominal_rows)&(fit["phase"][candidates]==0)&(
                    fit["episode"][candidates]==d["episode"])
                if eligible.any():
                    jj=candidates[eligible]
                    route_2=model(fit["vision"][jj],fit["prop"][jj])[2]
                    pose_1=body_route_to_world(r[eligible],d["base_xy"][eligible],d["base_yaw"][eligible])
                    pose_2=body_route_to_world(route_2,fit["base_xy"][jj],fit["base_yaw"][jj])
                    loss+=.8*F.smooth_l1_loss(pose_1,pose_2,beta=.04)
            if a.balance_release:
                release=d["phase"]>=5
                if release.any():
                    logits=(p[release,6]-p[release,5]).float()
                    target=(d["phase"][release]==6).float()
                    loss+=.35*F.binary_cross_entropy_with_logits(logits,target,pos_weight=target.new_tensor(1.6))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if step in (1,2,3) or step%50==0:
            log(dict(step=step,kind="train",loss=float(loss.detach())))
        if step%150==0 or step==a.steps:
            metrics=evaluate(model,val,a.dock_focus)
            log(dict(step=step,kind="validation",**metrics))
            payload=dict(architecture=ARCH,dim=dim,step=step,validation=metrics,state_dict=model.state_dict())
            if a.milestone_every>0 and step%a.milestone_every==0:
                path=a.out/f"step_{step:05d}.pt"
                torch.save(payload,path.with_suffix(".part"))
                path.with_suffix(".part").replace(path)
            if metrics["cost"]<best:
                best=metrics["cost"]
                tmp=a.out/"model.part"
                torch.save(payload,tmp)
                tmp.replace(a.out/"model.pt")
    best_checkpoint=torch.load(a.out/"model.pt",map_location="cpu",weights_only=True,mmap=True)
    model.load_state_dict(best_checkpoint["state_dict"],strict=True)
    test_result=evaluate(model,test,a.dock_focus)
    write(a.out/"test.json",dict(selected_step=best_checkpoint["step"],**test_result))
    write(a.out/"complete.json",dict(updates=a.steps,selected_step=best_checkpoint["step"],
        validation=best_checkpoint["validation"],held_out=test_result))

if __name__=="__main__":
    main()
