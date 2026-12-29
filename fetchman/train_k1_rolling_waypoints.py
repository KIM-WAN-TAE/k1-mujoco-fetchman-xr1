"""Train a causal body-frame waypoint and heading horizon from K1 command traces."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_k1_native_waypoint import ARCH as PARENT_ARCH, NativeWaypointHead, load_labels, wrap
from train_near_table_fetchman import PHASES, FrozenDINO, embed_data, write


ARCH = "k1_rolling_body_waypoints_v1"
SAMPLE_METERS = np.array([.18, .36, .54])
H = len(SAMPLE_METERS)
DOCK_VIS_M = .88
DOCK_ENTER_M = .44


def horizon(route, index, first_yaw, dock_yaw, offsets=SAMPLE_METERS):
    """Sample current outgoing command geometry, not future realized robot poses.

    `route` is the verified teacher's ordered waypoint command, already in the
    current body frame. `first_yaw` is the yaw requested on the current tick.
    Longer-horizon orientations follow the commanded tangent toward the next
    corner and rotate toward the separately requested shelf-facing yaw near dock.
    """
    vertices = np.vstack((np.zeros(2), route[index:]))
    segments = np.diff(vertices, axis=0)
    keep = np.linalg.norm(segments, axis=1) > 1e-8
    if not keep.any():
        return np.repeat(route[-1:,:], len(offsets), axis=0), np.full(len(offsets), dock_yaw)
    vertices = np.vstack((vertices[:1], vertices[1:][keep]))
    segments = np.diff(vertices, axis=0)
    dist = np.r_[0., np.cumsum(np.linalg.norm(segments, axis=1))]
    sample = offsets.clip(max=dist[-1])
    point = np.stack([np.interp(sample, dist, vertices[:,j]) for j in range(2)], axis=1)
    where = np.minimum(np.searchsorted(dist[1:], sample, side="right"), len(segments)-1)
    tangent = np.arctan2(segments[where,1], segments[where,0])
    turn = np.clip((.31-(dist[-1]-sample))/.24, 0., 1.)
    ref = tangent + turn*wrap(dock_yaw-tangent)
    # The nearest command keeps the recorded desired yaw. Later points transition
    # geometrically, with a bounded heading change, rather than using future poses.
    yaws = np.empty(len(offsets)); yaws[0] = first_yaw
    for i in range(1,len(offsets)):
        yaws[i] = yaws[i-1] + np.clip(wrap(ref[i]-yaws[i-1]), -.47, .47)
    return point, wrap(yaws)


def build_labels(source, dataset, episode):
    d = load_labels(source,dataset,episode,native_stages=True,turn_ramp=True,physical_done=True)
    phase = d["phase"]
    n = len(phase)
    xy = np.zeros((n,H,2),np.float32)
    angle = np.zeros((n,H),np.float32)
    for i in np.flatnonzero(phase == 0):
        xy[i], angle[i] = horizon(d["route"][i],d["segment"][i],d["yaw"][i],d["dock_yaw"][i])
    # Constrain behavior at the approach/precision boundary, retaining the
    # separately recorded shelf position and yaw as short geometric commands.
    align = phase == 1
    end = d["goal"][align]
    length = np.linalg.norm(end,axis=-1).clip(1e-8)
    ratio = np.minimum(1.,SAMPLE_METERS[None,:]/length[:,None])
    xy[align] = end[:,None,:] * ratio[:,:,None]
    angle[align] = d["dock_yaw"][align,None]
    dock = d["route"][:,-1].copy()
    dock[align] = d["goal"][align]
    gap = np.linalg.norm(dock,axis=-1)
    app = phase==0
    dock_valid = (app & (d["segment"]>=2) & (gap<DOCK_VIS_M)) | align
    dock_enter = (app & (d["segment"]==3) & (gap<DOCK_ENTER_M)) | align
    assert (np.linalg.norm(xy,axis=-1) <= SAMPLE_METERS[None,:]+1e-5).all()
    return dict(time=d["time"],phase=phase,xy=xy,angle=angle,nav=app|align,walk=app,dock=dock,
                dock_yaw=d["dock_yaw"],dock_valid=dock_valid,dock_enter=dock_enter,
                segment=d["segment"],base_xy=d["base_xy"],base_yaw=d["base_yaw"])


class RollingWaypointHead(nn.Module):
    def __init__(self,dim):
        super().__init__()
        parent = NativeWaypointHead(dim)
        self.image, self.core, self.phase = parent.image,parent.core,parent.phase
        self.register_buffer("mean",parent.mean)
        self.register_buffer("std",parent.std)
        self.plan = nn.Linear(192,H*4)
        self.shelf = nn.Linear(192,5)

    def forward(self,vision,prop):
        image = self.image(vision.float()).flatten(1)
        state = ((prop-self.mean)/self.std).clamp(-7,7)
        z = self.core(torch.cat((image,state),dim=-1))
        return self.plan(z).reshape(-1,H,4),self.shelf(z),self.phase(z)

    def warm_start(self,ck):
        assert ck["architecture"] == PARENT_ARCH
        mapping = {k:v for k,v in ck["state_dict"].items()
                   if k in {"mean","std"} or k.startswith(("image.","core.","phase."))}
        self.load_state_dict(mapping,strict=False)
        # Use the old terminal direction head as an initialization only.
        with torch.no_grad():
            self.shelf.weight[2:4].copy_(ck["state_dict"]["final_yaw.weight"])
            self.shelf.bias[2:4].copy_(ck["state_dict"]["final_yaw.bias"])


def angles(vector):
    return torch.atan2(vector[...,1].float(),vector[...,0].float())


def angular_error(pred,truth):
    d=angles(pred)-truth
    return torch.rad2deg(torch.atan2(d.sin(),d.cos()).abs())


def circular_loss(pred,yaw):
    true=torch.stack((yaw.cos(),yaw.sin()),dim=-1)
    pred=pred.float()
    return F.smooth_l1_loss(pred,true,beta=.10)+.22*(1-F.cosine_similarity(pred,true,dim=-1)).mean()


@torch.inference_mode()
def validate(model,d):
    model.eval(); result=[]
    for ids in torch.arange(len(d["phase"]),device=d["phase"].device).split(256):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            result.append(model(d["vision"][ids],d["prop"][ids]))
    plan,dock,stage=(torch.cat(x).float() for x in zip(*result))
    use=d["walk"]; close=d["dock_valid"]; entered=d["dock_enter"]; found=dock[:,4]>0
    xy=(plan[use,:,:2]-d["xy"][use]).norm(dim=-1).mean(0)
    yaw=angular_error(plan[use,:,2:],d["angle"][use]).mean(0)
    dockxy=(dock[close,:2]-d["dock"][close]).norm(dim=-1).mean()
    dockyaw=angular_error(dock[close,2:4],d["dock_yaw"][close]).mean()
    false_enter=(found & ~entered).sum()/(~entered).sum().clamp_min(1)
    enter_recall=(found & entered).sum()/entered.sum().clamp_min(1)
    recall={name:float((stage[d["phase"]==i].argmax(-1)==i).float().mean())
            for i,name in enumerate(PHASES) if (d["phase"]==i).any()}
    obj=float(xy.mean()+yaw.mean()*.002+dockxy*.90+dockyaw*.002+false_enter*.25+(1-enter_recall)*.07)
    return dict(cost=obj,approach_xy_mae_m=xy.tolist(),approach_yaw_mae_deg=yaw.tolist(),
                dock_xy_mae_m=float(dockxy),dock_yaw_mae_deg=float(dockyaw),
                dock_enter_recall=float(enter_recall),dock_enter_false_positive_rate=float(false_enter),phase_recall=recall,
                approach_rows=int(use.sum()),dock_pose_rows=int(close.sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("dataset","source","encoder","out","warm-start","vision-cache"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--steps",type=int,default=2600)
    p.add_argument("--seed",type=int,default=2143)
    p.add_argument("--augment",type=Path)
    a=p.parse_args(); assert a.steps>=200 and torch.cuda.is_available()
    torch.manual_seed(a.seed);torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    a.out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((a.dataset/"dataset.json").read_text())
    labels={ep["id"]:build_labels(a.source,a.dataset,ep["id"]) for ep in meta["episodes"]}
    print("Supervision aligned with original active commands on",len(labels),"episodes",flush=True)
    digest=hashlib.sha256(b"frozen-dino-spatial-v1")
    for file in sorted(a.encoder.iterdir()):
        stat=file.stat();digest.update(repr((file.name,stat.st_size,stat.st_mtime_ns)).encode())
    enc=FrozenDINO(a.encoder).cuda();dim=enc.dim
    buf=embed_data(a.dataset,enc,meta,cache=a.vision_cache,cache_namespace=digest.hexdigest())
    for split,d in buf.items():
        ids=d["episode"].unique().tolist(); tab={k:torch.from_numpy(np.concatenate([labels[e][k] for e in ids])) for k in labels[ids[0]]}
        assert torch.equal(tab["time"],d["time"])
        buf[split]={k:v.cuda() for k,v in {"vision":d["vision"],"prop":d["prop"],**tab}.items()}
    fit,validation,test=(buf[k] for k in ("fit","validation","test"))
    nominal=len(fit["phase"])
    if a.augment:
        with np.load(a.augment,allow_pickle=False) as archive:
            assert all(meta["split"][str(int(e))]=="fit" for e in np.unique(archive["episode"]))
            aug={name:torch.from_numpy(archive[name]).cuda() for name in fit if name!="vision"}
            rgb,prev=archive["rgb"],archive["previous"]
        features=[]
        with torch.inference_mode():
            for i in range(0,len(rgb),64):
                data=[torch.from_numpy(x[i:i+64]).cuda().permute(0,3,1,2) for x in (rgb,prev)]
                features.append(torch.stack([enc(x).half() for x in data],dim=1))
        aug["vision"]=torch.cat(features,dim=0)
        fit={k:torch.cat((v,aug[k])) for k,v in fit.items()}
        print(f"Added {len(fit['phase'])-nominal} fit-only shifted-view labels",flush=True)
    del enc
    model=RollingWaypointHead(dim).cuda()
    warm=torch.load(a.warm_start,weights_only=True,map_location="cpu",mmap=True)
    if warm["architecture"]==ARCH:model.load_state_dict(warm["state_dict"],strict=True)
    else:model.warm_start(warm)
    cfg=dict(architecture=ARCH,steps=a.steps,dim=dim,seed=a.seed,fit_episodes=[r["id"] for r in meta["episodes"] if r["split"]=="fit"],
          split=meta["split"],offsets_m=SAMPLE_METERS.tolist(),waypoint_labels="outgoing command geometry sampled at 18,36,54 cm along ordered commands",
          yaw_labels="current requested body yaw, bounded subsequent commanded tangents and separately requested dock yaw",
          warm_start=str(a.warm_start),inputs=["current and 0.32s past head RGB","joint angles","body angular velocity","sole contact"],
          outputs=["3 body-frame XY and yaw pairs","near-shelf body-frame docking target","dock entry probability","phase"],
          fixed_full_route_at_runtime=False,augmented_fit_rows=len(fit["phase"])-nominal)
    write(a.out/"config.json",cfg)
    weight=torch.where(fit["walk"],2.2,.68)*torch.where(fit["dock_valid"],2.0,1.)
    if a.augment:weight[nominal:]*=4.0
    counts=fit["phase"].bincount(minlength=len(PHASES)).clamp_min(1)
    stage_weight=(counts.float()/counts.sum()).pow(-.25); stage_weight/=stage_weight.mean()
    opt=torch.optim.AdamW(model.parameters(),lr=2.2e-4,weight_decay=.015)
    best=float("inf")
    def log(row):
        line=json.dumps(row,allow_nan=False);print(line,flush=True)
        with (a.out/"metrics.jsonl").open("a") as f:f.write(line+"\n")
    for step in range(1,a.steps+1):
        model.train()
        ids=torch.multinomial(weight,144,replacement=True); d={k:v[ids] for k,v in fit.items()}
        keep=d["nav"]; shelf=d["dock_valid"]
        prop=d["prop"].clone();prop[:,:23]+=.006*torch.randn_like(prop[:,:23])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            plan,dock,stage=model(d["vision"],prop)
            dxy=F.smooth_l1_loss(plan[keep,:,:2].float(),d["xy"][keep],beta=.034,reduction="none").mean((0,2))
            loss=4.0*dxy.mean()+.7*dxy[0]+.88*circular_loss(plan[keep,:,2:],d["angle"][keep])
            loss+=.34*F.binary_cross_entropy_with_logits(dock[:,4].float(),d["dock_enter"].float())
            loss+=.43*F.cross_entropy(stage.float(),d["phase"],weight=stage_weight)
            if shelf.any():
                loss+=3.5*F.smooth_l1_loss(dock[shelf,:2].float(),d["dock"][shelf],beta=.04)
                loss+=.62*circular_loss(dock[shelf,2:4],d["dock_yaw"][shelf])
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.2,error_if_nonfinite=True);opt.step()
        if step%100==0 or step==1:log(dict(step=step,kind="train",loss=float(loss.detach())))
        if step%200==0 or step==a.steps:
            val=validate(model,validation);log(dict(step=step,kind="validation",**val))
            if val["cost"]<best:
                best=val["cost"]
                torch.save(dict(architecture=ARCH,dim=dim,step=step,state_dict=model.state_dict(),validation=val),a.out/"model.part")
                (a.out/"model.part").replace(a.out/"model.pt")
    ck=torch.load(a.out/"model.pt",weights_only=True,map_location="cpu");model.load_state_dict(ck["state_dict"])
    test_result=validate(model,test)
    write(a.out/"complete.json",dict(updates=a.steps,selected_step=ck["step"],validation=ck["validation"],held_out=test_result))


if __name__=="__main__": main()
