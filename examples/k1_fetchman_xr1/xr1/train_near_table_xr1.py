"""Two XR-1 5B post-training conditions for the no-return, near-table task."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from train_xr1_grasp import (ACTION_EPS, BASE_REVISION, CustomCollate, HORIZON, WIDTH,
    atomic_json, build, cuda_batch, normalize_quantile, resize_image, restore_resume,
    save_inference, save_resume)

PROMPTS = {
    "A": ("Grasp the carton with both hands and lift it clear of the shelf.",
          "Place the lifted carton on the nearby table and release both hands."),
    "B": ("Precisely align the body with the carton, grasp with both hands and lift clear of the shelf.",
          "Precisely align the body with the nearby table, lower the carton onto it and release both hands."),
}
ARMS = np.array([5,6,9,10,13,14,17,18,21,22])
BODY = np.array([23,24,25])
BODY_LIMIT = np.array([.15,.15,.27], np.float32)

def messages(rgb, prompt):
    return [{"role":"user","content":[{"type":"image","image":rgb},
            {"type":"text","text":f"\n{prompt} /no_cot"}]},
            {"role":"assistant","content":[{"type":"text","text":"<cot></cot>"}]}]

def item_from_arrays(image, prompt, action, state, mask):
    def turn(role, text):
        return {"role":role,"content":[{"type":"text","text":text}]}
    return dict(messages=messages(image,prompt)+[turn("user","Robot state: <state>"),
                  turn("assistant","".join(f"<a_{j}>" for j in range(HORIZON))+"<score>")],
                action=action,state=state,action_mask=mask,vlm_action_target=action,
                vlm_action_mask=mask,vlm_action_actual_length=HORIZON)

class NearTableXR(Dataset):
    def __init__(self, root, split, version, stats=None):
        meta=json.loads((root/"dataset.json").read_text())
        self.prompts=PROMPTS[version]
        self.active=ARMS if version=="A" else np.r_[ARMS,BODY]
        self.mask=torch.zeros((HORIZON,WIDTH),dtype=torch.bool)
        self.mask[:,self.active]=True
        self.rows,self.data,self.handles=[],{},{}
        all_state,all_targets=[],[]
        phases=((2,), (5,)) if version=="A" else ((1,2),(4,5))
        for entry in meta["episodes"]:
            if entry["split"]!=split:
                continue
            ep=entry["id"]
            path=root/f"episode_{ep:03d}"
            with np.load(path/"supervision.npz",allow_pickle=False) as z:
                pose=z["joints"]; target=z["target"]; phase=z["phase"]
                way=z["waypoint"]; offsets=z["offsets"]
                valid=z["waypoint_valid"] if "waypoint_valid" in z.files else np.ones(len(phase),dtype=bool)
            # Output slots 23:26 are bounded, relative chassis deltas over the original
            # reference waypoint horizon. Base commands are zero during arm-only motion.
            output=np.zeros((len(pose),26),np.float32)
            output[:,ARMS]=target[:,ARMS]
            align=np.isin(phase,(1,4))
            output[align,23:26]=np.clip(way[align],-BODY_LIMIT,BODY_LIMIT)
            self.data[ep]=(path/"head.jpgpack",offsets,pose,output)
            skills=entry.get("supervised_skills",("grasp","place"))
            assert set(skills)<= {"grasp","place"} and "grasp" in skills
            for skill, labels in enumerate(phases):
                if ("grasp","place")[skill] not in skills:
                    continue
                ii=np.flatnonzero(np.isin(phase,labels))
                if version=="B":
                    assert valid[ii[np.isin(phase[ii],(1,4))]].all(),(ep,skill,"invalid base labels")
                assert len(ii)>=HORIZON and np.all(np.diff(ii)==1), (ep,skill,len(ii))
                end=int(ii[-1])
                for i in ii:
                    j=np.minimum(i+np.arange(HORIZON),end)
                    self.rows.append((ep,int(i),end,skill,int(phase[i])))
                    if stats is None:
                        all_targets.append(output[j])
                if stats is None:
                    all_state.append(pose[ii])
        assert self.rows, split
        if stats is None:
            y=np.stack(all_targets)
            mean=y.mean(0,dtype=np.float64);std=y.std(0,dtype=np.float64)
            std=np.maximum(std,.012)
            # Fixed scale and zero offset make residuals share meaning across skills.
            mean[:,23:26]=0.
            std[:,23:26]=[.06,.06,.15]
            lo,hi=np.percentile(np.concatenate(all_state), (1,99), axis=0)
            hi=np.maximum(hi,lo+.001)
            stats=dict(joint_order=meta["xr1_joint_order"],active_indices=self.active.tolist(),
                mean_per_action_step=mean.tolist(),std_per_action_step=std.tolist(),
                state_q01=lo.tolist(),state_q99=hi.tolist(),state_width=WIDTH,
                body_slots=BODY.tolist() if version=="B" else [],
                body_clip=BODY_LIMIT.tolist(), body_target="body-relative waypoint (dx m, dy m, d_yaw rad)")
        self.stats=stats
        self.mean,self.std,self.q01,self.q99=(np.asarray(stats[k],np.float32) for k in
            ("mean_per_action_step","std_per_action_step","state_q01","state_q99"))
        bins={}
        for r in self.rows:
            bins[(r[0],r[3],r[4])]=bins.get((r[0],r[3],r[4]),0)+1
        self.weights=[(1. if r[4] in (2,5) else .65)/bins[(r[0],r[3],r[4])] for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def close(self):
        for h in self.handles.values():
            h.close()
        self.handles.clear()

    def __getitem__(self, k):
        ep,i,end,skill,phase=self.rows[k]
        path,offsets,pose,output=self.data[ep]
        if ep not in self.handles:
            self.handles[ep]=path.open("rb")
        f=self.handles[ep]
        f.seek(int(offsets[i]))
        image=Image.open(io.BytesIO(f.read(int(offsets[i+1]-offsets[i])))).convert("RGB")
        image=resize_image(image,factor=32,max_pixels=80000)
        action=torch.zeros(HORIZON,WIDTH)
        j=np.minimum(i+np.arange(HORIZON),end)
        action[:,self.active]=torch.from_numpy(((output[j]-self.mean)/(self.std+ACTION_EPS))[:,self.active])
        state=torch.zeros(1,WIDTH)
        state[0,:23]=torch.from_numpy(normalize_quantile(pose[i],self.q01,self.q99))
        return item_from_arrays(image,self.prompts[skill],action,state,self.mask)

    def evaluation_items(self):
        groups={}
        for i,(ep,_,_,_,phase) in enumerate(self.rows):
            groups.setdefault((ep,phase),[]).append(i)
        result=[]
        for (_,phase),ix in sorted(groups.items()):
            for f in (.08,.39,.72,.91):
                result.append((phase,self[ix[round(f*(len(ix)-1))]]))
        self.close()
        return result

@torch.inference_mode()
def evaluate(model, examples, collate, dataset):
    model.eval()
    groups={}
    scale=torch.as_tensor(dataset.std+ACTION_EPS,device="cuda")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(1701)
        for phase,item in examples:
            packed=collate.processor.apply_chat_template(item["messages"][:2],tokenize=True,return_dict=True,
                                                         return_tensors="pt",do_resize=False)
            packed["position_ids"]=collate._position_ids(packed)
            packed.update(action=torch.zeros_like(item["action"])[None].bfloat16(),
                          action_mask=item["action_mask"][None], state=item["state"][None])
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred=model.generate(cuda_batch(packed))[0].float()
            delta=(pred[:,:26]-item["action"][:,:26].cuda())*scale
            values=[delta[:5,ARMS].abs().mean().item(),delta[:5,23:25].norm(dim=-1).mean().item(),
                    delta[:5,25].abs().mean().item()]
            groups.setdefault(phase,[]).append(values)
    model.train()
    model.vlm.eval()
    keys={1:"shelf_align",2:"grasp",4:"table_align",5:"place"}
    metrics={}
    for k,values in groups.items():
        arm,xy,yaw=map(float,np.mean(values,axis=0))
        metrics[keys[k]]=dict(arm_mae_rad=arm,body_xy_error_m=xy if len(dataset.active)>10 else None,
                             body_yaw_mae_rad=yaw if len(dataset.active)>10 else None)
    skill=np.mean([metrics[label]["arm_mae_rad"] for label in ("grasp","place")])
    correction=np.mean([v["body_xy_error_m"]+.15*v["body_yaw_mae_rad"]
                        for k,v in metrics.items() if "align" in k]) if len(dataset.active)>10 else 0.
    return dict(cost=float(skill+correction),skill_arm_mae_rad=float(skill),by_phase=metrics,samples=len(examples))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","base","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--variant",choices=("A","B"),required=True)
    p.add_argument("--steps",type=int,default=100000)
    p.add_argument("--eval-every",type=int,default=2000)
    p.add_argument("--checkpoint-every",type=int,default=1000)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--lr",type=float,default=4e-5)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--fit-only",action="store_true",
                   help="fit every episode with no offline validation or test split")
    a=p.parse_args()
    save_every=int(os.environ.get("XR1_RECOVERY_SAVE_EVERY",a.checkpoint_every))
    assert save_every>0
    assert min(a.steps,a.eval_every,a.batch,a.checkpoint_every)>0 and torch.cuda.is_available()
    a.out.mkdir(parents=True,exist_ok=a.resume)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    random.seed(42)
    fit=NearTableXR(a.dataset,"fit",a.variant)
    meta=(a.dataset/"dataset.json").read_bytes()
    inventory=json.loads(meta)
    if a.fit_only:
        assert set(inventory["split"].values())=={"fit"}
        assert sorted(fit.data)==sorted(e["id"] for e in inventory["episodes"])
        assert len(fit.data)==len(inventory["episodes"])
        val=test=None
    else:
        val=NearTableXR(a.dataset,"validation",a.variant,fit.stats)
        test=NearTableXR(a.dataset,"test",a.variant,fit.stats)
    cfg=dict(architecture="xr1_near_table_ab_v1",variant=a.variant,
        base_model="XiaomiRobotics/Xiaomi-Robotics-1-5B",base_revision=BASE_REVISION,
        prompts=list(PROMPTS[a.variant]), data_sha256=hashlib.sha256(meta).hexdigest(),split=inventory["split"],
        windows=dict(fit=len(fit),validation=len(val) if val is not None else 0,
                     test=len(test) if test is not None else 0),horizon=HORIZON,width=WIDTH,
        active_indices=fit.active.tolist(),steps=a.steps,lr=a.lr,batch=a.batch,
        eval_every=a.eval_every,checkpoint_every=a.checkpoint_every)
    if a.fit_only:
        cfg.update(fit_only=True,fit_episodes=len(fit.data),checkpoint_selection="latest")
    collate=CustomCollate()
    smoke=collate([fit[0],fit[len(fit)-1]])
    assert smoke["action"].shape==(2,HORIZON,WIDTH) and torch.equal(smoke["action_mask"][0],fit.mask)
    assert not smoke["action"][~smoke["action_mask"]].any()
    fit.close()
    print(json.dumps(cfg),flush=True)
    print("Loading official XR-1 on",torch.cuda.get_device_name(),flush=True)
    model=build(a.base)
    parameters={k:v for k,v in model.named_parameters() if v.requires_grad}
    cfg.update(trainable_keys=list(parameters),trainable_parameters=sum(v.numel() for v in parameters.values()))
    if (a.out/"config.json").exists():
        assert json.loads((a.out/"config.json").read_text())==cfg
        assert json.loads((a.out/"normalization.json").read_text())==fit.stats
    else:
        atomic_json(a.out/"config.json",cfg)
        atomic_json(a.out/"normalization.json",fit.stats)
    optimizer=torch.optim.AdamW(list(parameters.values()),lr=a.lr,weight_decay=.01,fused=True)
    initial,best=restore_resume(a.out,parameters,optimizer) if a.resume else (0,float("inf"))
    if a.fit_only:
        best=None
    print(f"Optimizer ready on {torch.cuda.get_device_name()}, initial step {initial}, peak GPU allocated MiB {torch.cuda.max_memory_allocated()//1024**2}",flush=True)
    samples=torch.multinomial(torch.as_tensor(fit.weights),a.steps*a.batch,replacement=True,
                              generator=torch.Generator().manual_seed(42))
    loader=DataLoader(fit,batch_size=a.batch,sampler=samples[initial*a.batch:].tolist(),num_workers=a.workers,
                      collate_fn=collate,pin_memory=True,multiprocessing_context="spawn" if a.workers else None)
    validation=val.evaluation_items() if val is not None else None
    def log(row):
        line=json.dumps(row,allow_nan=False)
        print(line,flush=True)
        with (a.out/"metrics.jsonl").open("a") as f:
            f.write(line+"\n")
    if initial:
        log(dict(step=initial,kind="resume"))
    elif a.fit_only:
        log(dict(step=0,kind="start",fit_episodes=len(fit.data)))
    else:
        log(dict(step=0,kind="validation",**evaluate(model,validation,collate,val)))
    start=time.monotonic()
    losses=[]
    for step,batch in enumerate(loader,initial+1):
        optimizer.zero_grad(set_to_none=True)
        lr=a.lr*min(step/100.,1.)*(.22+.78*(.5+.5*math.cos(math.pi*step/a.steps)))
        optimizer.param_groups[0]["lr"]=lr
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=model(cuda_batch(batch),return_loss=True)["loss"]
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(list(parameters.values()),1.,error_if_nonfinite=True)
        if step==1:
            output=model.action_output_layer.layers[-1].weight
            assert output.grad[fit.active].count_nonzero().item()
            assert not output.grad[~fit.mask[0]].count_nonzero().item()
            before=output[fit.active].detach().clone()
        optimizer.step()
        if step==1:
            assert not torch.equal(before,output[fit.active].detach())
        losses.append(loss.detach())
        if step in (1,2,3) or step%50==0:
            log(dict(step=step,kind="train",loss=torch.stack(losses).mean().item(),lr=lr,
                grad_norm=grad.item(),elapsed_s=round(time.monotonic()-start,1)))
            losses.clear()
        if not a.fit_only and (step in (100,a.steps) or step%a.eval_every==0):
            score=evaluate(model,validation,collate,val)
            log(dict(step=step,kind="validation",**score))
            if score["cost"]<best:
                best=score["cost"]
                save_inference(a.out,"model.safetensors",parameters)
                atomic_json(a.out/"best.json",dict(step=step,**score))
        if step in (100,a.steps) or step%save_every==0:
            if a.fit_only:
                save_inference(a.out,"model.safetensors",parameters)
                atomic_json(a.out/"snapshot.json",dict(
                    step=step, variant=a.variant, checkpoint="model.safetensors",
                    checkpoint_sha256=hashlib.sha256((a.out/"model.safetensors").read_bytes()).hexdigest(),
                    dataset_sha256=cfg["data_sha256"], fit_episodes=cfg["fit_episodes"]))
            save_resume(a.out,step,parameters,optimizer,best)
    save_inference(a.out,"final_model.safetensors",parameters)
    if a.fit_only:
        atomic_json(a.out/"complete.json",dict(steps=a.steps,checkpoint="final_model.safetensors",
                                             checkpoint_selection="latest",fit_only=True))
        return
    from safetensors.torch import load_file
    with torch.no_grad():
        for k,value in load_file(a.out/"model.safetensors").items():
            parameters[k].copy_(value)
    scored=evaluate(model,test.evaluation_items(),collate,test)
    best_record=json.loads((a.out/"best.json").read_text())
    atomic_json(a.out/"test.json",dict(checkpoint_step=best_record["step"],**scored))
    atomic_json(a.out/"complete.json",dict(steps=a.steps,best=best_record,held_out=scored))

if __name__=="__main__":
    main()
