"""Train a new rolling goal policy from unchanged RGB channels and learned mask rasters."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from mask_rolling_model import ARCH,FreshRolling,OFFSETS,bound_plan,pack_observation
from train_box_segmenter import SPLITS,Segmenter,images
from train_k1_rolling_waypoints import build_labels,horizon,FrozenDINO


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def safe_tensor(x,device='cuda'):
    return torch.as_tensor(np.array(x,copy=True),device=device)


@torch.inference_mode()
def encode(seg,threshold,encoder,rgb):
    result=[]; feats=[]
    for rows in np.array_split(rgb,max(1,(len(rgb)+63)//64)):
        x=safe_tensor(rows).permute(0,3,1,2)
        with torch.autocast('cuda',dtype=torch.bfloat16):m=seg(x.float()/255.).float().sigmoid()>=threshold
        area=m.sum((1,2));m &= ((area>=4)&(area<8000))[:,None,None]
        result.append(pack_observation(x,m).cpu())
        resized=np.stack([np.asarray(Image.fromarray(k).resize((112,84),Image.Resampling.BOX)) for k in rows])
        feats.append(encoder(safe_tensor(resized).permute(0,3,1,2)).half().cpu())
    return torch.cat(result),torch.cat(feats)


def data(a):
    mm=json.loads((a.dataset/'dataset.json').read_text()); ref=a.dataset.parent/'replay'; store=[]
    ck=torch.load(a.detector,map_location='cpu',weights_only=True)
    seg=Segmenter().cuda().eval();seg.load_state_dict(ck['state']);th=float(ck['threshold'])
    encoder=FrozenDINO(a.encoder).cuda().eval();dim=encoder.dim
    with np.load(a.reset,allow_pickle=False) as z:
        initial={int(e):r for e,*r in zip(z['episode'],z['rgb'],z['proto'],z['target'])}
    for ep in mm['episodes']:
        e=ep['id']; f=a.dataset/f'episode_{e:03d}'
        with np.load(a.mask_data/f'episode_{e:03d}.npz',allow_pickle=False) as index:
            ix=index['frame_index'][::2 if ep['split']=='fit' else 1]
            ticks=index['source_tick'][::2 if ep['split']=='fit' else 1]
        pr=np.maximum(0,ix-8); needed=np.unique(np.r_[ix,pr])
        assert ix[0]==0 and (ix%2==0).all()
        archive=getattr(a,'lerobot_source',None)
        if archive:
            rgb=archive.rgb(e,needed)
            state,lab,recorded_ticks=archive.supervision(e,ix)
            # Every original recording starts on waypoint segment zero.
            first_segment=0
        else:
            d=build_labels(ref,a.dataset,e)
            with np.load(f/'supervision.npz',allow_pickle=False) as z:
                recorded_ticks=z['source_tick'][ix]; offsets=z['offsets']; state=z['proprio'][ix]
            rgb=images(a.dataset,e,needed,offsets)
            lab={k:np.array(d[k][ix//2],copy=True) for k in ('phase','xy','angle','dock','dock_yaw','dock_valid','dock_enter')}
            first_segment=int(d['segment'][0])
        assert np.array_equal(ticks,recorded_ticks)
        rgb[0],state[0],zero=initial[e]
        ras,vis=encode(seg,th,encoder,rgb); now=np.searchsorted(needed,ix);then=np.searchsorted(needed,pr);cur=ras[now]; prev=ras[then]
        # Use the first physical reset command target, not the first stepped pose.
        dock_yaw=float(np.arctan2(zero[9],zero[8])); lab['dock'][0]=zero[6:8];lab['dock_yaw'][0]=dock_yaw
        lab['xy'][0],lab['angle'][0]=horizon(zero[:8].reshape(4,2),first_segment,float(lab['angle'][0,0]),dock_yaw)
        store.append(dict(**{k:torch.from_numpy(v) for k,v in lab.items()},image=torch.stack((cur,prev),1),vision=torch.stack((vis[now],vis[then]),1),prop=torch.from_numpy(state),
                          episode=torch.full((len(ix),),e),split=torch.full((len(ix),),SPLITS[ep['split']]),shifted=torch.zeros(len(ix),dtype=torch.bool),recovery=torch.zeros(len(ix),dtype=torch.int64)))
        print(f'encoded episode {e:03d}, {len(ix)} paired views',flush=True)
    with np.load(a.shifted,allow_pickle=False) as archive:
        keys=('phase','xy','angle','dock','dock_yaw','dock_valid','dock_enter','prop','episode','split')
        labels={k:torch.from_numpy(archive[k]) for k in keys}
        for eid,split in zip(labels['episode'].tolist(),labels['split'].tolist()):assert SPLITS[mm['split'][str(eid)]]==split
        before,vbefore=encode(seg,th,encoder,archive['previous']);after,vafter=encode(seg,th,encoder,archive['rgb'])
        store.append(dict(**labels,image=torch.stack((after,before),1),vision=torch.stack((vafter,vbefore),1),shifted=torch.ones(len(before),dtype=torch.bool),recovery=torch.zeros(len(before),dtype=torch.int64)))
    if a.recovery_views:
        with np.load(a.recovery_views,allow_pickle=False) as z:
            vals={k:torch.from_numpy(z[k]) for k in ('phase','xy','angle','dock','dock_yaw','dock_valid','dock_enter','prop','episode','split')}
            assert all(mm['split'][str(e)]=='fit' for e in vals['episode'].tolist()) and (vals['split']==0).all()
            x,xv=encode(seg,th,encoder,z['rgb']);prev_x,pv=encode(seg,th,encoder,z['previous']);n=len(x)
        store.append(dict(**vals,image=torch.stack((x,prev_x),1),vision=torch.stack((xv,pv),1),shifted=torch.zeros(n,dtype=torch.bool),recovery=torch.ones(n,dtype=torch.int64)))
    for p in a.self_rollout:
        with np.load(p,allow_pickle=False) as z:
            vals={k:torch.from_numpy(z[k]) for k in ('phase','xy','angle','dock','dock_yaw','dock_valid','dock_enter','prop','episode','image','vision')}
        n=len(vals['episode']); assert all(mm['split'][str(e)]=='fit' for e in vals['episode'].tolist())
        assert vals['image'].shape==(n,2,1,120,160) and vals['vision'].shape==(n,2,13,dim)
        store.append(dict(**vals,split=torch.zeros(n,dtype=torch.int64),shifted=torch.zeros(n,dtype=torch.bool),recovery=torch.full((n,),2)))
    return {k:torch.cat([v[k] for v in store]) for k in store[0]},dim


def circ(v,a):
    truth=torch.stack((a.cos(),a.sin()),-1)
    return (.80*(1-F.cosine_similarity(v.float(),truth,dim=-1))).mean()+.22*F.smooth_l1_loss(v.float(),truth,beta=.1)


def heading_error(v,a):
    d=torch.atan2(v[...,1],v[...,0])-a
    return torch.rad2deg(torch.atan2(d.sin(),d.cos()).abs())


@torch.inference_mode()
def evaluate(model,g):
    model.eval();outputs=[]
    for idx in torch.arange(len(g['phase']),device='cuda').split(112):
        with torch.autocast('cuda',dtype=torch.bfloat16):outputs.append(model(g['vision'][idx],g['prop'][idx],g['image'][idx]))
    p,s,c=[torch.cat(v).float() for v in zip(*outputs)];p=bound_plan(p)
    nav=g['phase']==0; near=g['dock_valid'];e=g['dock_enter'];allowed=s[:,4]>0; shifted=g['shifted']
    raw_d=(s[:,:2]-g['dock']).norm(dim=1)*100
    raw_p=(p[:,:,:2]-g['xy']).norm(dim=-1)*100
    dock=float(raw_d[near].mean());path=float(raw_p[nav].mean());yaw=float(heading_error(p[nav,:,2:],g['angle'][nav]).mean()); fpr=float((allowed&~e).sum()/(~e).sum())
    recall=float((allowed&e).sum()/e.sum().clamp_min(1)); shift_error=float(raw_d[near&shifted].mean());nominal_error=float(raw_d[near&~shifted].mean());
    return dict(rows=len(p), nominal_goal_cm=nominal_error,shifted_goal_cm=shift_error,all_goal_cm=dock,goal_yaw_deg=float(heading_error(s[near,2:4],g['dock_yaw'][near]).mean()),
                plan_xy_cm=raw_p[nav].mean(0).tolist(),plan_yaw_deg=yaw,entry_recall=recall,entry_fpr=fpr,phase_acc=float((c.argmax(-1)==g['phase']).float().mean()),
                cost=.42*path+.59*nominal_error+.38*shift_error+.21*yaw+4.8*fpr+1.3*(1-recall))


def move(raw,i):
    return {k:v[i].cuda().to(torch.float32 if k in ('xy','angle','dock','dock_yaw','prop') else v.dtype) for k,v in raw.items() if k!='split'}


def supervised_loss(plan,shelf,stage,target,stage_weights):
    p=bound_plan(plan.float()); s=shelf.float(); good=target['phase']<=1; close=target['dock_valid'].bool()
    loss=4.6*F.smooth_l1_loss(p[good,:,:2],target['xy'][good],beta=.032)+.60*F.smooth_l1_loss(p[good,0,:2],target['xy'][good,0],beta=.028)
    loss+=.9*circ(p[good,:,2:],target['angle'][good])
    loss+=.46*F.cross_entropy(stage.float(),target['phase'].long(),weight=stage_weights)
    loss+=.38*F.binary_cross_entropy_with_logits(s[:,4],target['dock_enter'].float())
    rec=target['recovery']>0
    if rec.any():loss+=.7*F.smooth_l1_loss(p[rec,0,1],target['xy'][rec,0,1],beta=.025)
    if close.any():loss+=4.6*F.smooth_l1_loss(s[close,:2],target['dock'][close],beta=.035)+.67*circ(s[close,2:4],target['dock_yaw'][close])
    return loss


def attach_lerobot(a):
    if getattr(a,'lerobot',None):
        from lerobot_samples import FetchManLeRobot
        a.lerobot_source=FetchManLeRobot(a.lerobot)
        requested=50 if not hasattr(a,'prepared_index') else 100
        need=set(range(50)) | (set(range(100,150)) if requested==100 else set())
        if not need.issubset(a.lerobot_source.rows):
            raise ValueError("LeRobot export lacks the requested complete episode set")
    return getattr(a,'lerobot_source',None)


def main(a):
    if not hasattr(a,"lerobot_source"):
        attach_lerobot(a)
    torch.manual_seed(a.seed); torch.set_num_threads(2);torch.set_float32_matmul_precision('high'); a.out.mkdir(parents=True,exist_ok=False)
    raw,dim=data(a)
    print('train/validation/test row counts',torch.bincount(raw['split']).tolist(),flush=True)
    tr,va,te=[move(raw,raw['split']==i) for i in range(3)];del raw
    model=FreshRolling(dim).cuda()
    if a.from_fresh:
        current=torch.load(a.from_fresh,map_location='cpu',weights_only=True)
        assert current['architecture']==ARCH and current['detector_sha256']==sha(a.detector)
        model.load_state_dict(current['state_dict'],strict=True)
    else:
        model.mean.copy_(tr['prop'].mean(0));model.std.copy_(tr['prop'].std(0).clamp_min(.02))
    config=dict(architecture=ARCH,initialization='random for mask detector, mask encoder and entire upper controller; image feature extractor is frozen generic DINO',seed=a.seed,
                input='unchanged full-color RGB observation pair, two aligned 120x160 binary masks, and 28-value proprioception',
                general_vision_encoder=str(a.encoder),encoder_weights_sha256=sha(a.encoder/'model.safetensors'),
                history_s=.32, offsets_m=list(OFFSETS), policy_reference_weights=None,distillation=False,detector_sha256=sha(a.detector),
                label_source='original simulation command geometry; no learned V3 output used',
                geometric_goal_projection=False,splits={n:int(len(v['phase'])) for n,v in zip(('fit','validation','test'),(tr,va,te))})
    if getattr(a,'lerobot_source',None):
        config.update(training_format='lerobot_v3',lerobot_export_manifest_sha256=sha(a.lerobot/'manifest.json'))
    if a.from_fresh:config.update(continuation_of_own_policy=sha(a.from_fresh),rendered_recovery_rows=int((tr['recovery']==1).sum()),own_rollout_rows=int((tr['recovery']==2).sum()))
    (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    lr=.00065 if a.from_fresh else .00125
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0015)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=a.steps,pct_start=.13)
    phase=tr['phase'];nav=(phase<=1); near=tr['dock_valid']; weights=torch.where(nav,2.6,.65)*torch.where(near,1.8,1.)*torch.where(tr['shifted'],1.7,1.)
    weights*=torch.where(tr['recovery']==2,5.,torch.where(tr['recovery']==1,1.45,1.))
    sizes=phase.bincount(minlength=7).float().clamp_min(1); stage_weights=(sizes/sizes.sum()).pow(-.27);stage_weights/=stage_weights.mean()
    best=float('inf'); selected=0
    for step in range(1,a.steps+1):
        model.train();idx=torch.multinomial(weights,a.batch,replacement=True);t={k:x[idx] for k,x in tr.items()};x=t['image'].clone(); q=t['prop'].clone()
        q[:,:23]+=.008*torch.randn_like(q[:,:23]); drop=torch.rand((len(q),2),device='cuda')<.075; x.masked_fill_(drop[:,:,None,None,None],0)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):p,s,c=model(t['vision'],q,x)
        l=supervised_loss(p,s,c,t,stage_weights)
        l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),4.0,error_if_nonfinite=True);opt.step();schedule.step()
        if step%100==0 or step==1:print(json.dumps(dict(step=step,loss=float(l.detach()))),flush=True)
        if step%200==0 or step==a.steps:
            val=evaluate(model,va);print(json.dumps(dict(step=step,validation=val)),flush=True)
            if val['cost']<best:
                best=val['cost'];selected=step
                ck=dict(architecture=ARCH,dim=dim,step=step,state_dict=model.state_dict(),detector_sha256=sha(a.detector),
                        encoder_sha256=config['encoder_weights_sha256'],validation=val)
                torch.save(ck,a.out/'model.part');(a.out/'model.part').replace(a.out/'model.pt')
    ck=torch.load(a.out/'model.pt',map_location='cpu',weights_only=True);model.load_state_dict(ck['state_dict'])
    result=dict(selected_step=selected,validation=ck['validation'],test=evaluate(model,te));(a.out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('dataset','mask-data','reset','shifted','detector','encoder','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--lerobot',type=Path);p.add_argument('--from-fresh',type=Path);p.add_argument('--recovery-views',type=Path);p.add_argument('--self-rollout',type=Path,nargs='*',default=[])
    p.add_argument('--steps',type=int,default=2600);p.add_argument('--batch',type=int,default=128);p.add_argument('--seed',type=int,default=831)
    main(p.parse_args())
