"""Fit local carry waypoints and body yaw from the original command tapes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_loaded_carry import (ENCODER, ORIGINAL, FrozenDINO, encode_frames, planar_rotate,
                                quat_yaw, state_input, wrap)

DT=.02
INTERVAL=.08
HORIZONS=(.32,.64)
STATES=('retreat','turn','table_align','table_arrived')
ROOT=Path(__file__).resolve().parent


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


class WaypointCarry(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.dim=dim
        self.vision=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,64),nn.SiLU())
        self.prop=nn.Sequential(nn.Linear(63,128),nn.LayerNorm(128),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(512,256),nn.LayerNorm(256),nn.SiLU(),
                                nn.Dropout(.08),nn.Linear(256,192),nn.SiLU())
        self.motion=nn.Linear(192,8)
        self.state=nn.Linear(192,4)
        self.destination=nn.Linear(192,4)
        self.register_buffer('mu',torch.zeros(63))
        self.register_buffer('sigma',torch.ones(63))

    def forward(self,v,p):
        h=self.fuse(torch.cat((self.vision(v).flatten(1),self.prop(((p-self.mu)/self.sigma).clamp(-9,9))),dim=1))
        xy,ang=self.motion(h).reshape(-1,2,4).split(2,dim=-1)
        goal=self.destination(h)
        return .24*torch.tanh(xy),F.normalize(ang,dim=-1),self.state(h),torch.cat((goal[:,:2],F.normalize(goal[:,2:],dim=-1)),dim=1)


def extract(encoder,dataset):
    spec=json.loads((dataset/'dataset.json').read_text())
    split=json.loads((ROOT.parent/'data_v7/dataset.json').read_text())['split']
    src=Path(spec['source'])
    orders=spec['navigation_joint_order']
    assert sorted(split.values()).count('fit')==45
    result={k:[] for k in ('fit','validation','test')}
    records=[]
    for info in spec['episodes']:
        eid=int(info['id']);group=split[str(eid)]
        assert group in result
        data=dataset/f'episode_{eid:03d}'
        raw=src/f'episode_{eid:03d}'/'independent_replay'
        r=json.loads((raw/'report.json').read_text())
        assert r['accepted'] and all(r['exact_handoff_and_placement'].values())
        h=r['replayed_trial']['handoff']
        c=h['records']['carry']
        start,stop=c['start_s'],c['end_s']
        turn,terminal=(x['start']['time_s'] for x in c['direct_phases'][1:])
        cp=next(raw.glob('loaded-commands-*.npz'));sp=next(raw.glob('handoff-*.npz'))
        with np.load(cp,allow_pickle=False) as z:tape=z['phase_and_planner_inputs']
        with np.load(sp,allow_pickle=False) as z: states=z['actual_state']; times=z['trace'][:,0]
        assert len(tape)==round((terminal-start)/DT) and np.all(tape[:,0]==2) and np.all(tape[:,1]==0),(eid,len(tape))
        base=int(np.searchsorted(times,start-1e-7))
        assert abs(times[base]-start)<1e-7
        init=states[base,:37]
        carry_yaw=float(quat_yaw(init[3:7]))
        finish=np.asarray(c['direct_place_xy_m'])
        facing=np.deg2rad(c['target_facing_deg'])
        with np.load(data/'supervision.npz',allow_pickle=False) as z:
            ix=np.flatnonzero((z['time']>=start-1e-7)&(z['time']<=stop+1e-7)&np.isin(z['phase'],(3,4)))[::2]
            t=z['time'][ix];ids=np.searchsorted(times,t-1e-7)
            assert np.allclose(times[ids],t,atol=1e-7,rtol=0)
            q=z['reference_qpos'][ix]; prop=z['proprio'][ix]
            vel=states[ids,37:39]
            earlier=np.maximum(ix-8,ix[0]); use=np.unique(np.r_[earlier,ix])
            v=encode_frames(encoder,data,z['offsets'],use)
            vision=torch.stack((v[np.searchsorted(use,ix)],v[np.searchsorted(use,earlier)]),dim=1)
            feature=state_input(prop,z['proprio'][earlier],q,init,vel,t-start)
        yw=quat_yaw(q[:,3:7]);local_goal=planar_rotate(finish-q[:,:2],-yw)
        target_heading=wrap(facing-yw)
        m=(ids-base).clip(min=0)
        primary=m<len(tape)
        phase=(t>=turn-1e-7).astype(np.int64)+(t>=terminal-1e-7)
        actual_arrival=(stop-t<=.50)&(np.linalg.norm(vel,axis=1)<=.07)&(prop[:,-2:].sum(axis=1)==2)
        phase[actual_arrival]=3
        label_xy=[];label_yaw=[]
        for sec in HORIZONS:
            # Integrate recorded commanded velocities, not future realized root poses.
            offset=np.arange(max(1,round(sec/DT)))
            tr=np.minimum(m[primary,None]+offset[None,:],len(tape)-1)
            active=m[primary,None]+offset[None,:]<len(tape)
            world=planar_rotate(np.sum(tape[tr,2:4]*active[...,None],axis=1)*DT,carry_yaw)
            xy=local_goal*np.minimum(1.,(.145*sec)/np.maximum(1.e-6,np.linalg.norm(local_goal,axis=1)))[:,None]
            xy[primary]=planar_rotate(world,-yw[primary])
            # Precision foothold sections have no SONIC tape. Their commanded
            # table waypoint supplies a bounded terminal lookahead.
            xy[actual_arrival]=0.
            angle=target_heading.copy()
            # Near-term desired body angle is distinct from movement direction.
            ahead=min(9,round(sec/(2*DT)))
            angle[primary]=wrap(carry_yaw+tape[np.minimum(m[primary]+ahead,len(tape)-1),4]-yw[primary])
            label_xy.append(xy);label_yaw.append(np.c_[np.cos(angle),np.sin(angle)])
        result[group].append(dict(v=vision,p=torch.from_numpy(feature),xy=torch.from_numpy(np.stack(label_xy,1)).float(),
              yaw=torch.from_numpy(np.stack(label_yaw,1)).float(),s=torch.from_numpy(phase),
              goal=torch.from_numpy(np.c_[local_goal,np.cos(target_heading),np.sin(target_heading)]).float(),
              case=torch.full((len(t),),eid),tp=torch.from_numpy(primary)))
        row=dict(case=eid,split=group,n=len(t),tape_rows=len(tape),tape_backed_samples=int(primary.sum()),
                 tape_sha256=sha(cp),source_episode=info['source_episode'])
        records.append(row);print(json.dumps(row),flush=True)
    assert {k:len(v) for k,v in result.items()}=={'fit':45,'validation':1,'test':4}
    return {k:{j:torch.cat([x[j] for x in v]) for j in v[0]} for k,v in result.items()},records,orders


@torch.inference_mode()
def metrics(net,d):
    xy,yaw,s,g=map(torch.cat,zip(*(tuple(x.cpu() for x in net(d['v'][i].cuda().float(),d['p'][i].cuda()))
            for i in torch.arange(len(d['s'])).split(180))))
    def deg(x,y):
        cross=x[...,0]*y[...,1]-x[...,1]*y[...,0]
        return torch.rad2deg(torch.atan2(cross,(x*y).sum(-1))).abs()
    mask=d['tp']; moving=d['xy'][:,0].norm(dim=-1)>.012
    cm=(xy-d['xy']).norm(dim=-1)*100
    zz=deg(yaw,d['yaw'])
    return dict(samples=len(d['s']),command_tape_samples=int(mask.sum()),waypoint_error_cm=cm.mean(0).tolist(),
                tape_waypoint_error_cm=cm[mask].mean(0).tolist(),moving_waypoint_error_cm=cm[moving].mean(0).tolist(),
                body_yaw_error_deg=zz.mean(0).tolist(),state_accuracy=float((s.argmax(-1)==d['s']).float().mean()),
                table_goal_error_cm=float((g[:,:2]-d['goal'][:,:2]).norm(dim=-1).mean()*100))


def main(a):
    torch.manual_seed(74163);torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    a.out.mkdir(parents=True,exist_ok=False)
    manifest=sha(a.dataset/'dataset.json')
    encoder_sha=sha(a.encoder/'model.safetensors')
    if a.cache and a.cache.is_file():
        cc=torch.load(a.cache,map_location='cpu',weights_only=True)
        assert (cc['manifest'],cc['encoder_sha'])==(manifest,encoder_sha)
        sets,recs,order,dim=(cc[k] for k in ('sets','recs','order','dim'))
    else:
        enc=FrozenDINO(a.encoder).cuda().eval()
        dim=enc.dim
        sets,recs,order=extract(enc,a.dataset)
        del enc
        if a.cache:
            torch.save(dict(sets=sets,recs=recs,order=order,dim=dim,manifest=manifest,encoder_sha=encoder_sha),
                       a.cache.with_suffix('.part'))
            a.cache.with_suffix('.part').replace(a.cache)
    fit=sets['fit'];net=WaypointCarry(dim).cuda()
    net.mu.copy_(fit['p'].mean(0));net.sigma.copy_(fit['p'].std(0).clamp(.025))
    opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.014)
    class_weights=(fit['s'].bincount(minlength=4).float().clamp_min(1)**-.3)
    class_weights=(class_weights/class_weights.mean()).cuda()
    config=dict(architecture='k1_loaded_fetchman_local_waypoint_v1',dataset_sha256=manifest,encoder_sha256=encoder_sha,
                navigation_joint_order=order,episodes=recs,horizons_s=list(HORIZONS),update_s=INTERVAL,
                fit_episodes=45,validation_episodes=1,test_episodes=4,phases=list(STATES),
                labels='original recorded planner commands; bounded lookahead to recorded commanded terminal goal when no tape',
                inputs='rolling head RGB, proprioception, local odometry; no live reference route',augmentation='existing observations with small proprio/time perturbations')
    (a.out/'protocol.json').write_text(json.dumps(config,indent=2)+'\n')
    best=float('inf')
    for step in range(1,a.steps+1):
        net.train()
        i=torch.randint(len(fit['s']),(144,))
        p=fit['p'][i].cuda()
        noisy=p+net.sigma[None,:]*.045*torch.randn_like(p)
        noisy[:,26:28]=p[:,26:28];noisy[:,54:56]=p[:,54:56]
        noisy[:,-1:]=(p[:,-1:]*(.88+.24*torch.rand_like(p[:,-1:]))+.022*torch.randn_like(p[:,-1:])).clamp(0,1.7)
        xy,y,s,g=net(fit['v'][i].cuda().float(),noisy)
        target=fit['xy'][i].cuda()
        motion=(F.smooth_l1_loss(xy,target,reduction='none',beta=.025).mean((1,2))
                *(1+1.4*(target[:,0].norm(dim=-1)>.012))).mean()
        angle=(1-(y*fit['yaw'][i].cuda()).sum(-1)).mean()
        dest=fit['goal'][i].cuda()
        loss=13*motion+2.2*angle+.42*F.cross_entropy(s,fit['s'][i].cuda(),weight=class_weights)+(
             2.2*F.smooth_l1_loss(g[:,:2],dest[:,:2],beta=.035)+.72*(1-(g[:,2:]*dest[:,2:]).sum(-1)).mean())
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
        if step%200==0 or step==a.steps:
            net.eval();m=metrics(net,sets['validation'])
            score=m['moving_waypoint_error_cm'][0]+.13*m['body_yaw_error_deg'][0]+.23*m['table_goal_error_cm']
            print(json.dumps(dict(step=step,score=score,validation=m)),flush=True)
            if score<best:
                best=score
                torch.save(dict(step=step,config=config,dim=dim,state_dict={k:v.cpu() for k,v in net.state_dict().items()}),a.out/'model.pt')
    ck=torch.load(a.out/'model.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(ck['state_dict']);net.eval()
    result=dict(step=ck['step'],validation=metrics(net,sets['validation']),held_out_test=metrics(net,sets['test']))
    (a.out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);p.add_argument('--cache',type=Path)
    p.add_argument('--steps',type=int,default=1400)
    p.add_argument('--dataset',type=Path,default=ORIGINAL);p.add_argument('--encoder',type=Path,default=ENCODER)
    main(p.parse_args())
