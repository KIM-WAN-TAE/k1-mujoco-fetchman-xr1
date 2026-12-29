"""Visual FetchMan K1 adaptation with a waypoint sequence and learned task state."""
import argparse
from collections import deque
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from dino_walk_policy import FrozenDINO


HORIZON=8
PHASES=("approach","shelf_align","grasp_lift","loaded_walk","table_align","place","done")
SCALE=(.35,.2,1.4)
NAV_PHASES=(0,1,3,4)
ARCH="k1_near_table_fetchman_waypoint_v1"
# Sample at 12.5 Hz with visual history of 0.32 s.
STRIDE, PREVIOUS=2, 8

def write(path,obj):
    temp=path.with_suffix(".part")
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    temp.replace(path)

class WaypointPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        from official_fetchman_k1 import OfficialBodyPolicy
        self.base=OfficialBodyPolicy(config)
        self.phase=nn.Sequential(nn.LayerNorm(3*self.base.fusion+28),nn.Linear(3*self.base.fusion+28,192),
                                 nn.GELU(),nn.Dropout(.08),nn.Linear(192,len(PHASES)))
        # The K1 initialization has no meaning for the new waypoint decision.
        self.base.direction.requires_grad_(False)

    def encode(self, visual, prop):
        # This embedding is constant, never the expert's stage or target identity.
        goal=torch.zeros(len(prop),dtype=torch.long,device=prop.device)
        memory,anchor,stop,_=self.base.features(visual,prop,goal)
        vision=memory[:,:-1].reshape(len(prop),2,visual.shape[-2],self.base.fusion)
        summary=torch.cat((vision[:,0].mean(1),vision[:,1].mean(1),memory[:,-1],
                  ((prop-self.base.state_mean)/self.base.state_std).clamp(-8,8)),dim=-1)
        return memory,anchor,stop,self.phase(summary)

    def forecast(self,visual,prop):
        memory,anchor,stop,phase=self.encode(visual,prop)
        waypoint=self.base.predict(memory,anchor).float()
        return waypoint,stop.float(),phase.float()

def pack_targets(phase,way,ix):
    end=np.r_[np.flatnonzero(phase[1:]!=phase[:-1]),len(phase)-1]
    chunk_indices=np.minimum(ix[:,None]+STRIDE*np.arange(HORIZON)[None,:],
                            end[np.searchsorted(end,ix)][:,None])
    motion=np.isin(phase[ix],NAV_PHASES)
    chunk=way[chunk_indices].copy()
    chunk[~motion]=0
    stop=~motion|(np.linalg.norm(chunk[:,:,:2],axis=-1).max(1)<.021)&(np.abs(chunk[:,:,2]).max(1)<.055)
    return chunk,stop

def embed_data(root,enc,meta,cache=None,cache_namespace=None):
    rows={kind:{key:[] for key in ("vision","prop","phase","chunk","stop","episode","time")}
          for kind in ("fit","validation","test")}
    dev=next(enc.parameters()).device
    if cache is not None:
        assert cache_namespace
        cache.mkdir(parents=True,exist_ok=True)
    for ep in meta["episodes"]:
        path=root/f"episode_{ep['id']:03d}"
        with np.load(path/"supervision.npz",allow_pickle=False) as z:
            length=len(z["phase"])
            # Put every fourth raw image into one of the temporal views, including odd
            # phase edges in the training targets without looking into the future.
            ix=np.arange(0,length,STRIDE)
            prev=np.maximum(ix-PREVIOUS,0)
            offset=z["offsets"]
            visible=np.unique(np.r_[ix,prev])
            frames=path/"head.jpgpack"
            entry=None
            if cache is not None:
                stat=frames.stat()
                key=hashlib.sha256(repr((cache_namespace,ep["source_episode"],stat.st_size,stat.st_mtime_ns,
                    STRIDE,PREVIOUS,length,hashlib.sha256(offset.tobytes()).hexdigest())).encode()).hexdigest()[:24]
                entry=cache/f"{ep['id']:03d}_{key}.pt"
            reused=entry is not None and entry.is_file()
            if reused:
                feats=torch.load(entry,weights_only=True,map_location="cpu",mmap=True)
                assert len(feats)==len(visible) and feats.dtype==torch.float16
            else:
                batches=[]
                with frames.open("rb") as f:
                    for batch in np.array_split(visible,max(1,(len(visible)+63)//64)):
                        images=[]
                        for i in batch:
                            f.seek(int(offset[i]))
                            rgb=Image.open(io.BytesIO(f.read(int(offset[i+1]-offset[i])))).convert("RGB")
                            images.append(np.asarray(rgb.resize((112,84),Image.Resampling.BOX)))
                        x=torch.from_numpy(np.stack(images)).to(dev).permute(0,3,1,2)
                        batches.append(enc(x).half().cpu())
                feats=torch.cat(batches)
                if entry is not None:
                    import os
                    part=entry.with_suffix(f".{os.getpid()}.part")
                    torch.save(feats,part)
                    part.replace(entry)
            visual=torch.stack((feats[np.searchsorted(visible,ix)],feats[np.searchsorted(visible,prev)]),1)
            chunk,stop=pack_targets(z["phase"],z["waypoint"],ix)
            buf=rows[ep["split"]]
            for k,v in dict(vision=visual,prop=z["proprio"][ix],phase=z["phase"][ix].astype(np.int64),
                    chunk=chunk,stop=stop,episode=np.full(len(ix),ep["id"]),time=z["time"][ix]).items():
                buf[k].append(torch.as_tensor(v))
            action="Reused" if reused else "Encoded"
            print(f"{action} {len(ix)} head RGB observations from episode {ep['id']} ({ep['split']})",flush=True)
    return {group:{k:torch.cat(v) for k,v in fields.items()} for group,fields in rows.items()}

def summarize(d, waypoint, stop, phase):
    labels=d["phase"];scale=torch.tensor(SCALE,device=phase.device)
    pred=waypoint[:,0]*scale;ref=d["chunk"][:,0]
    target_phase=phase.argmax(-1)
    stop=stop.sigmoid()>=.5
    motion=torch.isin(labels,torch.tensor(NAV_PHASES,device=labels.device))
    walking=motion&(ref[:,:2].norm(dim=-1)>.025)
    e=pred-ref
    angles=torch.atan2(pred[:,1],pred[:,0])-torch.atan2(ref[:,1],ref[:,0])
    angles=torch.atan2(angles.sin(),angles.cos()).abs()
    phase_accuracy={}
    for k,name in enumerate(PHASES):
        take=labels==k
        phase_accuracy[name]=float((target_phase[take]==k).float().mean()) if take.any() else None
    transitions={}
    for i in d["episode"].unique().tolist():
        only=d["episode"]==i
        tt=d["time"][only]; true=labels[only]; guessed=target_phase[only]
        events={}
        for k in range(1,len(PHASES)):
            where=torch.nonzero(true==k).flatten()
            signaled=torch.nonzero((guessed[:-1]==k)&(guessed[1:]==k)).flatten()
            if len(where):
                events[PHASES[k]]=float(tt[signaled[0]+1]-tt[where[0]]) if len(signaled) else None
        transitions[str(i)]=events
    xy=float(e[motion,:2].norm(dim=-1).mean())
    yaw=float(torch.atan2(e[motion,2].sin(),e[motion,2].cos()).abs().mean())
    bal=float(np.mean([v for v in phase_accuracy.values() if v is not None]))
    ang=float(torch.rad2deg(angles[walking]).mean())
    fstop=float(stop[walking].float().mean())
    return dict(cost=xy+.17*yaw+.18*(1-bal)+.10*fstop+.0006*ang,
                waypoint_xy_mae_m=xy,facing_mae_rad=yaw,moving_direction_mae_deg=ang,
                phase_balanced_accuracy=bal,phase_recall=phase_accuracy,false_stop_moving=fstop,
                two_sample_first_phase_signal_delta_s=transitions)

@torch.inference_mode()
def validate(model,d):
    model.eval()
    batches=[]
    for ix in torch.arange(len(d["phase"]),device=d["phase"].device).split(128):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            batches.append(model.forecast(d["vision"][ix],d["prop"][ix]))
    p,s,h=(torch.cat(entries) for entries in zip(*batches,strict=True))
    return summarize(d,p,s,h)

class PhaseHandoff:
    """Latch only forward transitions and do not require a brief subphase to win argmax."""
    def __init__(self):
        self.stage=0
        self.votes=0
        self.age=0

    def update(self,scores,allow):
        self.age+=1
        following=min(self.stage+1,len(PHASES)-1)
        evidence=float(scores[following])
        if self.stage==3:
            # The table-side setup is brief. A confident learned PLACE state also
            # authorizes entering table alignment; it does not skip the XR-1
            # correction window or trigger release itself.
            evidence+=float(scores[5])
        min_age=4 if self.stage==4 else 0
        if allow and self.stage<6 and self.age>=min_age and evidence>=.45 and evidence>float(scores[self.stage]):
            self.votes+=1
            if self.votes>=2:
                self.stage=following
                self.votes=0
                self.age=0
        else:
            self.votes=0
        return self.stage

class NearTableRuntime(nn.Module):
    """Camera/proprio only. FSM uses predicted phase and observed support, not demo time/pose."""
    def __init__(self,path,encoder,variant):
        super().__init__()
        checkpoint=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        assert checkpoint["architecture"]==ARCH and variant in ("A","B")
        self.model=WaypointPolicy(checkpoint["config"])
        self.model.load_state_dict(checkpoint["state_dict"],strict=True)
        self.encoder=FrozenDINO(encoder)
        self.history=deque(maxlen=5)
        self.variant=variant
        self.handoff=PhaseHandoff()

    @torch.inference_mode()
    def forward(self,head_rgb,proprio,allow_handoff=True):
        x=self.encoder(head_rgb)
        self.history.append(x)
        v=torch.stack((x,self.history[0]),dim=1)
        with torch.autocast(proprio.device.type,dtype=torch.bfloat16,enabled=proprio.is_cuda):
            waypoint,stop,logits=self.model.forecast(v,proprio)
        scores=logits.softmax(-1)[0]
        stage=self.handoff.update(scores.tolist(),allow_handoff)
        owner="none" if stage==6 else ("fetchman" if stage in
              ((0,1,3,4) if self.variant=="A" else (0,3)) else "xr1")
        body=waypoint[0,0]*torch.tensor(SCALE,device=waypoint.device)
        return dict(phase=PHASES[stage],owner=owner,phase_probabilities=scores,
            waypoint=body,move_direction=torch.atan2(body[1],body[0]),stop_probability=stop[0].sigmoid())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("dataset","encoder","warm-start","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--max-steps",type=int,default=2000)
    p.add_argument("--min-steps",type=int,default=600)
    p.add_argument("--eval-every",type=int,default=100)
    p.add_argument("--patience",type=int,default=5)
    a=p.parse_args()
    assert 0<a.min_steps<=a.max_steps and torch.cuda.is_available()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(6202)
    ck=torch.load(a.warm_start,map_location="cpu",weights_only=True,mmap=True)
    config=ck["official_config"]
    model=WaypointPolicy(config)
    model.base.load_state_dict(ck["model"],strict=True)
    del ck
    meta_bytes=(a.dataset/"dataset.json").read_bytes()
    meta=json.loads(meta_bytes)
    cache=a.out/"visual_cache.pt"
    signature=hashlib.sha256(meta_bytes+(a.encoder/"config.json").read_bytes()).hexdigest()
    if cache.is_file():
        data=torch.load(cache,map_location="cpu",weights_only=True,mmap=True)
        assert data.pop("signature")==signature
    else:
        encoder=FrozenDINO(a.encoder).cuda()
        data=embed_data(a.dataset,encoder,meta)
        del encoder
        torch.save(data|{"signature":signature},cache.with_suffix(".part"))
        cache.with_suffix(".part").replace(cache)
    data={k:{name:x.cuda() for name,x in v.items()} for k,v in data.items()}
    fit,val,test=(data[x] for x in ("fit","validation","test"))
    model.cuda()
    # Retain released vision adapter and most of the flow prior.
    model.base.image.requires_grad_(False)
    model.base.flow.requires_grad_(False)
    model.base.flow.blocks[-2:].requires_grad_(True)
    model.base.flow.input_proj.requires_grad_(True)
    model.base.flow.output_proj.requires_grad_(True)
    model.base.state_mean.copy_(fit["prop"].mean(0))
    model.base.state_std.copy_(fit["prop"].std(0).clamp_min(.025))
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=1.4e-4,weight_decay=.008)
    state_counts=fit["phase"].bincount(minlength=len(PHASES)).float()
    weights=(state_counts.sum()/state_counts[fit["phase"]]).sqrt()
    # Temper balancing so that an eight-frame DONE dwell does not dominate the fit.
    weights=weights.clamp(max=weights.median()*4.)
    scale=torch.tensor(SCALE,device="cuda")
    run_cfg=dict(architecture=ARCH,input=["head_rgb_current","head_rgb_0.32s_ago","28d_proprioception"],
                 outputs=["dx_body_m","dy_body_m","facing_delta_rad","stop_probability","phase_logits"],
                 phase_names=list(PHASES),waypoint_scale=list(SCALE),split=meta["split"],max_steps=a.max_steps,
                 min_steps=a.min_steps,warm_start=str(a.warm_start),vision_encoder=str(a.encoder),data_sha256=signature)
    write(a.out/"config.json",run_cfg)
    def log(data):
        line=json.dumps(data,allow_nan=False)
        with (a.out/"metrics.jsonl").open("a") as f:
            f.write(line+"\n")
        print(line,flush=True)
    log(dict(step=0,kind="validation",**validate(model,val)))
    stale=0
    best=float("inf")
    for step in range(1,a.max_steps+1):
        model.train()
        ix=torch.multinomial(weights,64,replacement=True)
        target=(fit["chunk"][ix]/scale).clamp(-1.,1.)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            mem,anchor,stop,phase=model.encode(fit["vision"][ix],fit["prop"][ix])
            base=anchor.detach().float()+torch.randn_like(target)*.20
            t=torch.rand(len(ix),device=target.device)
            trial=torch.lerp(base,target,t[:,None,None])
            flow=model.base.flow(trial,t,mem)
            loss=(2.4*F.smooth_l1_loss(anchor,target,beta=.10)+.70*F.mse_loss(flow,target-base)
                  +.78*F.cross_entropy(phase,fit["phase"][ix])
                  +.40*F.binary_cross_entropy_with_logits(stop,fit["stop"][ix].float()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if step in (1,2,3) or step%50==0:
            log(dict(step=step,kind="train",loss=float(loss.detach())))
        if step%a.eval_every==0 or step==a.max_steps:
            result=validate(model,val)
            log(dict(step=step,kind="validation",**result))
            if result["cost"]<best-1.e-4:
                best=result["cost"];stale=0
                tmp=a.out/"model.pt.part"
                torch.save(dict(architecture=ARCH,config=config,step=step,validation=result,
                            state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}),tmp)
                tmp.replace(a.out/"model.pt")
            else:
                stale+=1
            if step>=a.min_steps and stale>=a.patience:
                break
    checkpoint=torch.load(a.out/"model.pt",map_location="cpu",weights_only=True,mmap=True)
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    scored=validate(model,test)
    write(a.out/"test.json",dict(selected_step=checkpoint["step"],**scored))
    write(a.out/"complete.json",dict(steps=step,selected_step=checkpoint["step"],
        validation=checkpoint["validation"],held_out=scored))

if __name__=="__main__":
    main()
