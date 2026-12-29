"""Imitate contact-verified loaded transfer commands after a successful grasp."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from dino_walk_policy import FrozenDINO

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2]
SOURCES = WORK/"runs/k1_near_table_ab50_jointfix_20261209"
CAMPAIGNS = ("fetchman_hardcase_collection_20261209", "fetchman_hardcase_plus17_20261209")
ENCODER = WORK/"runs/k1_fetchman_official_k1/encoder"
ORIGINAL = SOURCES/"data"
STATES = ("retreat", "turn", "table_align", "table_arrived")
HISTORY = 8
VALIDATION = {(0, 12), (1, 1)}
TEST = {(0, 29), (0, 21), (0, 6), (1, 10)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def planar_rotate(vec, theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.stack((c*vec[..., 0]-s*vec[..., 1], s*vec[..., 0]+c*vec[..., 1]), axis=-1)


def quat_yaw(q):
    w,x,y,z=np.moveaxis(q,-1,0)
    return np.arctan2(2.*(w*z+x*y),1.-2.*(y*y+z*z))


def state_input(prop, prev, q, start_q, world_vel, age):
    angle = quat_yaw(q[...,3:7])
    starting = quat_yaw(start_q[...,3:7])
    a = wrap(angle-starting)
    travel = planar_rotate(q[...,:2]-start_q[...,:2], -starting)
    speed = planar_rotate(world_vel[...,:2], -angle)
    return np.concatenate((prop,prev,travel,np.cos(a)[...,None],np.sin(a)[...,None],
                           speed,np.clip(age/20.,0,2)[...,None]),axis=-1).astype(np.float32)


def vision_summary(token):
    return torch.stack((token[:,0],token[:,1:].mean(1),token[:,1:1+(token.shape[1]-1)//2].mean(1)),dim=1)


class LoadedCarry(nn.Module):
    """Causal RGB + proprioception. Joint target chunk and measured phase head."""
    def __init__(self, dim, order, last_target=False):
        super().__init__()
        self.last_target=last_target
        input_dim=63+(23 if last_target else 0)
        self.register_buffer("perm",torch.tensor(order,dtype=torch.long))
        self.register_buffer("mu",torch.zeros(input_dim))
        self.register_buffer("sigma",torch.ones(input_dim))
        self.vision=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,72),nn.SiLU())
        self.proprio=nn.Sequential(nn.Linear(input_dim,128),nn.LayerNorm(128),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(2*3*72+128,256),nn.LayerNorm(256),nn.SiLU(),
                                nn.Dropout(.08),nn.Linear(256,192),nn.SiLU())
        self.motor=nn.Linear(192,3*23)
        self.phase=nn.Linear(192,4)
        self.table=nn.Linear(192,4)

    def forward(self, vision, prop):
        v=self.vision(vision).flatten(1)
        hidden=self.fuse(torch.cat((v,self.proprio(((prop-self.mu)/self.sigma).clamp(-9,9))),dim=1))
        joint=prop[:,-23:] if self.last_target else prop[:,:23].index_select(1,self.perm)
        motor=joint[:,None,:]+(.18 if self.last_target else .62)*torch.tanh(self.motor(hidden).reshape(-1,3,23))
        return motor,self.phase(hidden),self.table(hidden)


@torch.inference_mode()
def encode_frames(encoder, folder, offsets, indices):
    vals=[]
    with (folder/"head.jpgpack").open("rb") as f:
        for batch in np.array_split(indices,max(1,(len(indices)+63)//64)):
            images=[]
            for i in batch:
                f.seek(int(offsets[i]))
                payload=f.read(int(offsets[i+1]-offsets[i]))
                with Image.open(io.BytesIO(payload)) as im:
                    images.append(np.asarray(im.convert("RGB").resize((160,120),Image.Resampling.BOX)))
            frame=torch.from_numpy(np.stack(images)).cuda().permute(0,3,1,2)
            vals.append(vision_summary(encoder(frame)).half().cpu())
    return torch.cat(vals)


def load_data(encoder):
    groups={k:[] for k in ("fit","validation","test")}
    episodes=[]
    reference_order=None
    for src,name in enumerate(CAMPAIGNS):
        root=SOURCES/name/"carry_success_dataset"
        spec=json.loads((root/"dataset.json").read_text())
        nav,legacy=spec["navigation_joint_order"],spec["xr1_joint_order"]
        order=[nav.index(x) for x in legacy]
        if reference_order is None:reference_order=(order,nav,legacy)
        assert reference_order==(order,nav,legacy)
        for folder in sorted(root.glob("episode_*")):
            j=json.loads((folder/"provenance.json").read_text())
            eid=j["case"]; ident=(src,eid)
            split="test" if ident in TEST else "validation" if ident in VALIDATION else "fit"
            assert j["verified"] and j["replay"]["passed"] and j["replay"].get("trace_within_tolerance",j["replay"]["exact_state_reproduction"])
            assert j["teacher"]["lift_passed"] and j["teacher"]["carry_passed"] and not j["replay"]["contact_substeps"]
            c=j["teacher"]["records"]["carry"]
            a,b=float(c["start_s"]),float(c["end_s"])
            assert b>a+4 and len(c["direct_phases"])==3
            turn,table=(float(z["start"]["time_s"]) for z in c["direct_phases"][1:])
            assert a<turn<=table<=b
            with np.load(folder/"supervision.npz",allow_pickle=False) as z:
                raw=np.flatnonzero((z["time"]>=a-1.e-6)&(z["time"]<b-1.e-6)&np.isin(z["phase"],(3,4)))
                assert len(raw)>=90 and np.all(np.diff(raw)==1)
                prev=np.maximum(raw-HISTORY,raw[0]); use=np.unique(np.r_[raw,prev])
                feat=encode_frames(encoder,folder,z["offsets"],use)
                vision=torch.stack((feat[np.searchsorted(use,raw)],feat[np.searchsorted(use,prev)]),dim=1)
                t=z["time"][raw]; q=z["reference_qpos"][raw]; speeds=z["measured_physics_state"][raw,37:39]
                p=z["proprio"][raw]
                prop=state_input(p,z["proprio"][prev],q,q[0],speeds,t-a)
                phase=(t>=turn-1.e-6).astype(np.int64)+(t>=table-1.e-6)
                ready=(b-t<=.42)&(np.linalg.norm(speeds,axis=1)<.07)&(p[:,-2:].sum(axis=1)==2)
                phase[ready]=3
                assert ready.any(),(folder, b-t[-1],p[-4:,-2:],speeds[-4:])
                cmd=np.minimum(raw[:,None]+np.arange(3)[None,:],raw[-1])
                finish=np.asarray(c["direct_place_xy_m"])
                table_delta=planar_rotate(finish-q[:,:2],-quat_yaw(q[:,3:7]))
                yaw=wrap(np.deg2rad(c["target_facing_deg"])-quat_yaw(q[:,3:7]))
                values=dict(v=vision,p=prop,m=z["target"][cmd],s=phase,
                            goal=np.c_[table_delta,np.cos(yaw),np.sin(yaw)].astype(np.float32),
                            tm=(t-a).astype(np.float32),ep=np.full(len(t),100*src+eid,dtype=np.int64))
                groups[split].append({k:torch.as_tensor(x) for k,x in values.items()})
                rec=dict(id=100*src+eid,campaign=src,raw_case=eid,episode=str(folder),split=split,offset_cm=j["offset_cm"],
                         frames=len(t),first_tick=int(z["source_tick"][raw[0]]),carry_start_s=a,carry_end_s=b,
                         turn_start_s=turn,table_start_s=table,phase_counts=np.bincount(phase,minlength=4).tolist(),
                         target_table_xy_m=finish.tolist(),target_table_heading_deg=c["target_facing_deg"],attempt=j["attempt"])
                episodes.append(rec)
                print(json.dumps(rec),flush=True)
    ds={k:{n:torch.cat([e[n] for e in es]) for n in es[0]} for k,es in groups.items()}
    return ds,episodes,reference_order


def load_original(encoder, root, last_target):
    """Read all 50 corrected, independently replay-verified original demos."""
    spec=json.loads((root/"dataset.json").read_text())
    assert spec["motor_target_schema"]=="sonic-policy-order-to-xr1-by-joint-name-v2"
    split=json.loads((HERE.parent/"data_v7/dataset.json").read_text())["split"]
    nav,legacy=spec["navigation_joint_order"],spec["xr1_joint_order"]
    order=[nav.index(x) for x in legacy]
    source=Path(spec["source"])
    groups={k:[] for k in ("fit","validation","test")}
    episodes=[]
    assert {x["id"] for x in spec["episodes"]}==set(range(50))
    for e in spec["episodes"]:
        eid=e["id"]; group=split[str(eid)]
        folder=root/f"episode_{eid:03d}"
        raw_folder=source/f"episode_{eid:03d}"/"independent_replay"
        cold=json.loads((raw_folder/"report.json").read_text())
        assert cold["accepted"] and all(cold["exact_handoff_and_placement"].values())
        h=cold["replayed_trial"]["handoff"]
        assert cold["replayed_trial"]["episode"]==e["source_episode"]
        assert h["lift_passed"] and h["carry_passed"]
        c=h["records"]["carry"]
        a,b=float(c["start_s"]),float(c["end_s"])
        turn,table=(float(q["start"]["time_s"]) for q in c["direct_phases"][1:])
        assert a<turn<=table<=b+1e-7
        raw_handoff=next(raw_folder.glob("handoff-*.npz"))
        with np.load(raw_handoff,allow_pickle=False) as z: physics=z["actual_state"]; trace=z["trace"]; commands=z["motor_targets"]
        with np.load(folder/"supervision.npz",allow_pickle=False) as z:
            raw=np.flatnonzero((z["time"]>=a-1e-6)&(z["time"]<b-1e-6)&np.isin(z["phase"],(3,4)))
            assert len(raw)>=90 and np.all(np.diff(raw)==1)
            t=z["time"][raw]
            ix=np.searchsorted(trace[:,0],t-1e-7)
            assert np.allclose(trace[ix,0],t,atol=1e-7,rtol=0)
            q=z["reference_qpos"][raw]; p=z["proprio"][raw]
            assert np.array_equal(q,physics[ix,:37])
            vel=physics[ix,37:39]
            prev=np.maximum(raw-HISTORY,raw[0]); use=np.unique(np.r_[raw,prev])
            enc=encode_frames(encoder,folder,z["offsets"],use)
            vision=torch.stack((enc[np.searchsorted(use,raw)],enc[np.searchsorted(use,prev)]),dim=1)
            prop=state_input(p,z["proprio"][prev],q,q[0],vel,t-a)
            if last_target:prop=np.c_[prop,commands[ix]].astype(np.float32)
            phase=(t>=turn-1.e-6).astype(np.int64)+(t>=table-1.e-6)
            finish=np.asarray(h["learned_placement_waypoint_world"])
            heading=h["learned_placement_facing_deg"]
            yaw=wrap(np.deg2rad(heading)-quat_yaw(q[:,3:7]))
            ready=(b-t<=.50)&(np.linalg.norm(vel,axis=1)<.07)&(p[:,-2:].sum(axis=1)==2)
            phase[ready]=3
            cmd=np.minimum(raw[:,None]+np.arange(3)[None,:],raw[-1])
            values=dict(v=vision,p=prop,m=z["target"][cmd],s=phase,
                        goal=np.c_[planar_rotate(finish-q[:,:2],-quat_yaw(q[:,3:7])),np.cos(yaw),np.sin(yaw)].astype(np.float32),
                        tm=(t-a).astype(np.float32),ep=np.full(len(t),eid,dtype=np.int64))
            groups[group].append({k:torch.as_tensor(x) for k,x in values.items()})
            rec=dict(id=eid,episode=str(folder),handoff=str(raw_handoff),split=group,offset_cm=e["offset_cm"],
                     frames=len(t),physical_start_trace_tick=int(ix[0]),carry_start_s=a,carry_end_s=b,
                     turn_start_s=turn,table_start_s=table,phase_counts=np.bincount(phase,minlength=4).tolist(),
                     target_table_xy_m=finish.tolist(),target_table_heading_deg=heading,source_episode=e["source_episode"],
                     box_before_lift_z_m=h["records"]["grasp"]["start_box_xyz_m"][2])
            episodes.append(rec)
            print(json.dumps(rec),flush=True)
    assert {k:len(d) for k,d in groups.items()}==dict(fit=45,validation=1,test=4)
    ds={k:{n:torch.cat([e[n] for e in es]) for n in es[0]} for k,es in groups.items()}
    return ds,episodes,(order,nav,legacy)


@torch.inference_mode()
def evaluate(model,d):
    predictions=[]
    for ids in torch.arange(len(d["s"])).split(128):
        predictions.append(tuple(x.cpu() for x in model(d["v"][ids].cuda().float(),d["p"][ids].cuda())))
    m,score,g=(torch.cat(x) for x in zip(*predictions)); truth=d["s"];pred=score.argmax(1)
    conf=torch.bincount(4*truth+pred,minlength=16).reshape(4,4)
    recall=(conf.diag()/conf.sum(1).clamp_min(1)).tolist()
    ages=[]
    for ep in torch.unique(d["ep"]):
        j=d["ep"]==ep;p=pred[j]; t=d["tm"][j]; y=truth[j]
        times=[]
        for k in (1,2,3):
            gt=t[y>=k]
            q=torch.where((p[:-1]>=k)&(p[1:]>=k))[0]
            times.append(None if not len(gt) or not len(q) else float(t[q[0]]-gt[0]))
        ages.append(dict(episode=int(ep),transition_time_pred_minus_truth_s=times))
    return dict(frames=len(truth),state_accuracy=float((pred==truth).float().mean()),state_macro_recall=float(np.mean(recall)),
                state_recall=dict(zip(STATES,recall)),state_confusion_rows_truth=conf.tolist(),state_transition_age=ages,
                early_arrived_false_positive_rate=float(((pred==3)&(truth!=3)).sum()/(truth!=3).sum()),
                executed_joint_target_mae_rad=float((m[:,0]-d["m"][:,0]).abs().mean()),
                table_relative_goal_mae_cm=float((g[:,:2]-d["goal"][:,:2]).norm(dim=1).mean()*100))


def main(a):
    torch.manual_seed(154381)
    random.seed(154381)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    a.out.mkdir(parents=True,exist_ok=False)
    enc=FrozenDINO(a.encoder).cuda().eval()
    assert not (a.supplemental and a.last_target)
    ds,episodes,(order,nav,legacy)=load_data(enc) if a.supplemental else load_original(enc,a.dataset,a.last_target)
    model=LoadedCarry(enc.dim,order,a.last_target).cuda()
    del enc
    fit,validation,test=(ds[k] for k in ("fit","validation","test"))
    model.mu.copy_(fit["p"].mean(0));model.sigma.copy_(fit["p"].std(0).clamp(.025))
    opt=torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.012)
    weights=(fit["s"].bincount().float().clamp_min(1)**-.42)
    weights=weights/(weights.mean());weights=weights.cuda()
    best=float("inf")
    report=dict(architecture="k1_loaded_carry_causal_bc_v2" if a.last_target else "k1_loaded_carry_causal_bc_v1",
                last_executed_target_input=a.last_target,encoder_sha256=sha(a.encoder/"model.safetensors"),states=STATES,
                dataset_scope="supplemental 25" if a.supplemental else "original 50 full demos, only post-lift transport samples",
                dataset_sha256=None if a.supplemental else sha(a.dataset/"dataset.json"),
                navigation_joint_order=nav,trained_joint_order=legacy,permutation=order,episodes=episodes,
                training_examples={k:len(d["s"]) for k,d in ds.items()},state_input="no demo phase or target in observations",
                scope="after held lift until stable table approach, no grasp or release")
    (a.out/"protocol.json").write_text(json.dumps(report,indent=2)+"\n")
    for step in range(1,a.steps+1):
        model.train()
        ix=torch.randint(len(fit["s"]),(112,))
        v=fit["v"][ix].cuda().float()
        p=fit["p"][ix].cuda()
        noisy=p+torch.randn_like(p)*.006
        noisy[:,26:28]=p[:,26:28]
        noisy[:,54:56]=p[:,54:56]
        if a.last_target:noisy[:,-23:]=p[:,-23:]+.002*torch.randn_like(p[:,-23:])
        m,s,g=model(v,noisy)
        act=fit["m"][ix].cuda();state=fit["s"][ix].cuda();goal=fit["goal"][ix].cuda()
        motor=F.smooth_l1_loss(m,act,beta=.03)
        loss=5*motor+.62*F.cross_entropy(s,state,weight=weights)+.9*F.smooth_l1_loss(g,goal,beta=.04)
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
        if step%200==0 or step==a.steps:
            model.eval(); val=evaluate(model,validation)
            score=val["executed_joint_target_mae_rad"]+.25*(1-val["state_macro_recall"])+.15*val["early_arrived_false_positive_rate"]
            print(step,score,val,flush=True)
            if score<best:
                best=score
                ck=dict(config=report,state_dict={k:v.cpu() for k,v in model.state_dict().items()},dim=model.vision[0].normalized_shape[0],step=step)
                torch.save(ck,a.out/"model.pt")
    selected=torch.load(a.out/"model.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(selected["state_dict"])
    model.eval()
    metrics=dict(select_step=selected["step"],validation=evaluate(model,validation),held_out_test=evaluate(model,test))
    (a.out/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("--steps",type=int,default=2400);p.add_argument("--encoder",type=Path,default=ENCODER)
    p.add_argument("--dataset",type=Path,default=ORIGINAL);p.add_argument("--supplemental",action="store_true")
    p.add_argument("--last-target",action="store_true")
    main(p.parse_args())
