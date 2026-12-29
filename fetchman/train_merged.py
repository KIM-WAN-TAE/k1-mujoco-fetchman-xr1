"""Retrain the original FetchMan upper policy with 50 additional waypoint/yaw demonstrations."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch

import train_fresh_mask_policy as train
from supervision import FIELDS, preflight

SPLITS = train.SPLITS
OLD_DATA = train.data
REGIONS = {0:'original', 1:'center', 2:'right', 3:'pico'}

def region_metrics(model, split):
    parts={}
    for n,name in REGIONS.items():
        lo,hi=((0,50),(100,125),(125,150),(200,2**31))[n]
        take=(split['episode']>=lo)&(split['episode']<hi)
        if not take.any(): continue
        g={k:v[take] for k,v in split.items()}
        out=train_eval(model,g)
        # New real shifted-position recordings are nominal trajectories, not interventions.
        parts[name]={k:(v if not isinstance(v,float) or np.isfinite(v) else None) for k,v in out.items()}
    return parts

train_eval=train.evaluate
def evaluate(model,g):
    result=train_eval(model,g)
    by=region_metrics(model,g)
    result['by_region']=by
    if all(k in by for k in ('original','center','right')):
        result['cost_pooled']=result['cost']
        per_new=lambda p: .59*p['nominal_goal_cm']+.42*sum(p['plan_xy_cm'])/3+.21*p['plan_yaw_deg']+4.8*p['entry_fpr']+1.3*(1-p['entry_recall'])
        result['cost']=.5*by['original']['cost']+.25*per_new(by['center'])+.25*per_new(by['right'])
    return result

def write_json(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def data(a):
    store=[]
    original,dim=OLD_DATA(a)
    store.append(original)
    ck=torch.load(a.detector,map_location='cpu',weights_only=True)
    seg=train.Segmenter().cuda().eval();seg.load_state_dict(ck['state'])
    dino=train.FrozenDINO(a.encoder).cuda().eval()
    assert dino.dim==dim
    pico=getattr(a,'pico_source',None)
    all_rows=a.new_rows+(pico.manifest["episodes"] if pico else [])
    for ep in all_rows:
        e=ep['source_episode']
        stride=8 if ep['split']=='fit' else 4
        if ep['region']=='pico':
            t=pico.valid_frames(ep['id'])
            ix=t[::stride]
            if not len(ix): raise ValueError(f"No valid Pico supervision for {e}")
        else:
            f=a.new_dataset/f'episode_{e:03}'
            ix=np.arange(0,ep['frames'],stride)
        pr=np.maximum(0,ix-8)
        needed=np.unique(np.r_[ix,pr])
        archive=pico if ep['region']=='pico' else getattr(a,'lerobot_source',None)
        if archive:
            rgb=archive.rgb(ep['id'],needed)
            prop,labels,_=archive.supervision(ep['id'],ix)
        else:
            with np.load(f/'supervision.npz',allow_pickle=False) as z:
                rgb=train.images(a.new_dataset,e,needed,z['offsets'])
                prop=z['proprio'][ix]
            with np.load(f/'labels.npz',allow_pickle=False) as prepared:
                labels={key: prepared[key][ix] for key in FIELDS}
        ras,vis=train.encode(seg,float(ck['threshold']),dino,rgb)
        now,then=np.searchsorted(needed,ix),np.searchsorted(needed,pr)
        new=dict(**{k:torch.from_numpy(v) for k,v in labels.items()},
                 image=torch.stack((ras[now],ras[then]),1),vision=torch.stack((vis[now],vis[then]),1),
                 prop=torch.from_numpy(prop),episode=torch.full((len(ix),),ep['id']),
                 split=torch.full((len(ix),),SPLITS[ep['split']]),
                 shifted=torch.zeros(len(ix),dtype=torch.bool),recovery=torch.zeros(len(ix),dtype=torch.int64))
        assert new.keys()==original.keys()
        store.append(new)
        print(f"encoded new {e} {ep['region']} {ep['split']}: {len(ix)} paired views",flush=True)
    del dino,seg
    merged={k:torch.cat([s[k] for s in store]) for k in original}
    masks=merged['image'].any(dim=(1,2,3,4))
    audit={}
    for reg in REGIONS:
        lo,hi=((0,50),(100,125),(125,150),(200,2**31))[reg]
        sel=(merged['episode']>=lo)&(merged['episode']<hi)
        if not sel.any():continue
        audit[REGIONS[reg]]={}
        for split,code in SPLITS.items():
            keep=sel&(merged['split']==code)
            audit[REGIONS[reg]][split]=dict(rows=int(keep.sum()),mask_nonempty_fraction=float(masks[keep].float().mean()),phases=merged['phase'][keep].bincount(minlength=7).tolist())
    write_json(a.out/'encoded_data_audit.json',audit)
    # Old and new models are scored on the same untouched frames.
    baseline=torch.load(a.baseline_model,map_location='cpu',weights_only=True)
    model=train.FreshRolling(dim).cuda()
    model.load_state_dict(baseline['state_dict'],strict=True)
    write_json(a.out/'baseline_metrics.json',dict(test=evaluate(model,train.move(merged,merged['split']==SPLITS['test']))))
    del model
    return merged,dim

def run(a):
    baseline,new=preflight(a)
    a.new_rows=new
    prepared=json.loads(a.prepared_index.read_text())
    assert prepared['schema_version']==1 and prepared['version']==100
    assert prepared['splits']==dict(Counter(e['split'] for e in baseline['episodes']+new))
    assert prepared['source_manifests']=={key:train.sha(path/'dataset.json')
        for key,path in [('original_50',a.dataset),('center_right_50',a.new_dataset)]}
    for ep in new:
        f=a.new_dataset/f"episode_{ep['source_episode']:03d}"/'labels.npz'
        assert train.sha(f)==prepared['labels_sha256'][ep['source_episode']]
    rows=[dict(id=e['id'],source_episode=e['source_episode'],split=e['split'],frames=e['frames'],region='original') for e in baseline['episodes']]+new
    write_json(a.out.parent/'dataset_100.json',dict(episodes=rows,
        splits=dict(Counter(e['split'] for e in rows)),phase_names=baseline['phase_names'],
        source_manifests={str(p/'dataset.json'):train.sha(p/'dataset.json') for p in (a.dataset,a.new_dataset)},
        label_notes='New 50: captured real MuJoCo RGB/proprio/commands through grasp. Keep recorded true stages. Full-motion suffix has no paired RGB pack and is not used for new labels. Original 50 retain all recorded phases and original augmentation split. Seven-logit checkpoint ABI preserved.',
        holdout_unit='complete episode by shelf region'))
    archive=train.attach_lerobot(a)
    if archive and archive.manifest["prepared_manifest_sha256"] != train.sha(a.prepared_index):
        raise ValueError("LeRobot was exported from a different prepared dataset")
    if a.pico_lerobot:
        from lerobot_samples import FetchManLeRobot
        a.pico_source=FetchManLeRobot(a.pico_lerobot)
        m=a.pico_source.manifest
        if m["version"]!="pico" or m.get("provenance")!="qualified Pico live only":
            raise ValueError("Expected a qualified Pico Live LeRobot export")
        if not all(e["id"]>=200 and e["region"]=="pico" and len(a.pico_source.valid_frames(e["id"])) for e in m["episodes"]):
            raise ValueError("Invalid Pico training supervision")
    if a.preflight_only: return
    train.data=data
    train.evaluate=evaluate
    a.from_fresh=None
    a.self_rollout=[]
    train.main(a)
    config=json.loads((a.out/'config.json').read_text())
    config.update(initialization='Fresh mask feature encoder, fusion, and waypoint, shelf, and phase heads. Existing generic DINO and separately trained box segmenter are frozen.',
                  optimization_steps=a.steps,optimizer='AdamW',scheduler='OneCycleLR',
                  dataset_episodes=len(rows),dataset_splits=dict(Counter(e['split'] for e in rows)),
                  dataset_manifest_sha256=train.sha(a.out.parent/'dataset_100.json'),
                  label_source='Original command supervision and recorded waypoint/yaw commands of 50 new center/right demonstrations; commands never enter model inputs',
                  baseline_model_sha256=train.sha(a.baseline_model))
    if a.pico_lerobot:
        config.update(pico_episodes=len(a.pico_source.rows),pico_manifest_sha256=train.sha(a.pico_lerobot/"manifest.json"),
                      pico_episode_splits=dict(Counter(e["split"] for e in a.pico_source.rows.values())))
    write_json(a.out/'config.json',config)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('dataset','mask-data','reset','shifted','detector','encoder','recovery-views','new-dataset','baseline-model','prepared-index','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--lerobot',type=Path);p.add_argument('--pico-lerobot',type=Path);p.add_argument('--steps',type=int,default=3600);p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seed',type=int,default=831);p.add_argument('--preflight-only',action='store_true')
    run(p.parse_args())
