"""Train RGB-only carton segmentation on the sidecar; keep original scene coordinates."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

H, W = 240, 320
DEVICE = 'cuda'
SPLITS = {'fit': 0, 'validation': 1, 'test': 2}


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Segmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.PixelUnshuffle(2), block(12, 16), block(16, 16))
        self.mid = nn.Sequential(block(16, 24, 2), block(24, 24))
        self.low = nn.Sequential(block(24, 32, 2), block(32, 32), block(32, 32))
        self.up = block(32 + 24, 24)
        self.head = nn.Sequential(block(24 + 16, 16), nn.Conv2d(16, 1, 1))

    def forward(self, x):
        a = self.stem(x)
        b = self.mid(a)
        c = self.low(b)
        v = self.up(torch.cat([F.interpolate(c, size=b.shape[-2:], mode='nearest'), b], axis=1))
        return self.head(torch.cat([F.interpolate(v, size=a.shape[-2:], mode='nearest'), a], axis=1))[:, 0]


def images(root, eid, indices, offsets):
    out = np.empty((len(indices), H, W, 3), np.uint8)
    with (root/f'episode_{eid:03d}'/'head.jpgpack').open('rb') as f:
        for j, k in enumerate(indices):
            f.seek(int(offsets[k]))
            with Image.open(io.BytesIO(f.read(int(offsets[k + 1] - offsets[k])))) as im:
                out[j] = im.convert('RGB')
    return out


def read_data(root, sidecar, reset_path):
    path = root/'dataset.json'
    meta = json.loads(path.read_text())
    man = json.loads((sidecar/'manifest.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == man['dataset_sha256']
    n = sum(m['frames'] for m in man['episodes'])
    rgb = np.empty((n,H,W,3), np.uint8)
    mask = np.empty((n,H//2,W//2), np.uint8)
    eid, index, split, phase = (np.empty(n,np.int32) for _ in range(4))
    with np.load(reset_path,allow_pickle=False) as z:
        reset={int(e):(rgb,bits) for e,rgb,bits in zip(z['episode'],z['rgb'],z['mask_bits'])}
    cursor = 0
    for ep in meta['episodes']:
        e = ep['id']
        with (np.load(sidecar/f'episode_{e:03d}.npz', allow_pickle=False) as m,
              np.load(root/f'episode_{e:03d}'/'supervision.npz', allow_pickle=False) as z):
            ix = m['frame_index']
            assert np.array_equal(m['source_tick'], z['source_tick'][ix])
            assert np.array_equal(m['time'], z['time'][ix])
            s = slice(cursor, cursor + len(ix)); cursor += len(ix)
            rgb[s] = images(root,e,ix,z['offsets'])
            a = np.unpackbits(m['mask_bits'], axis=-1)
            assert np.array_equal(a.sum((1,2)),m['pixel_count'])
            a[m['pixel_count'] < 12] = 0
            assert ix[0]==0
            rgb[s.start],bits=reset[e]
            a[0]=np.unpackbits(bits,axis=-1)
            mask[s] = a.reshape(-1,H//2,2,W//2,2).sum((2,4))
            eid[s], index[s], split[s], phase[s] = e, ix, SPLITS[ep['split']], m['phase']
    assert cursor == n
    return (torch.from_numpy(rgb).to(DEVICE).permute(0,3,1,2), torch.from_numpy(mask).to(DEVICE),
            dict(episode=eid, frame=index, split=split, phase=phase))


def appearance(x, strength):
    n = len(x)
    r = torch.rand((n, 1, 1, 1), device=x.device)
    mixing = (r - .10).clamp_min(0.) * strength
    x = x*(1-mixing) + x.roll(1,1)*mixing
    gain = 1. + (torch.rand((n,3,1,1), device=x.device)*2.-1.)*.53*strength
    light = 1. + (torch.rand((n,1,1,1), device=x.device)*2.-1.)*.44*strength
    shift = (torch.rand((n,3,1,1), device=x.device)*2.-1.)*.105*strength
    return (x*gain*light + shift).clamp(0,1)


def stress(x, kind):
    if kind == 'channel_mix':
        return (.30*x+.70*x.roll(1,1)).clamp(0,1)
    if kind == 'dim_cool':
        return (x*torch.tensor([.48,.65,.88],device=x.device)[None,:,None,None]+.018).clamp(0,1)
    return x


def geometry(p, threshold):
    """A gated observation, not a scene ID, world pose or simulator target."""
    b = p >= threshold
    weight = b.float()
    a = weight.sum((1,2)); seen = a >= 4
    u = torch.arange(p.shape[2], device=p.device)*2+.5
    v = torch.arange(p.shape[1], device=p.device)*2+.5
    xs, ys = weight.sum(1), weight.sum(2)
    cx = (xs*u).sum(1) / a.clamp_min(1)
    cy = (ys*v).sum(1) / a.clamp_min(1)
    sx = ((xs*(u-cx[:,None]).square()).sum(1) / a.clamp_min(1)).sqrt()
    sy = ((ys*(v-cy[:,None]).square()).sum(1) / a.clamp_min(1)).sqrt()
    g = torch.stack([cx,cy,sx,sy,(a*4).log1p(),(p*weight).sum((1,2))/a.clamp_min(1)],1)
    return seen, g.masked_fill(~seen[:,None],0), b


def set_stats(pred, ref, t):
    seen, features, b = geometry(pred, t)
    true = ref.sum((1,2)) > 0
    rb = ref > 0
    tp = (seen & true).sum().item(); fp = (seen & ~true).sum().item(); fn = (~seen & true).sum().item()
    both = seen & true
    _, true_g, _ = geometry(rb.float(), .5)
    errs = (features[both,:2]-true_g[both,:2]).norm(dim=1)
    iou = ((b & rb).sum((1,2)) / (b | rb).sum((1,2)).clamp_min(1))[true]
    return dict(n=len(pred), positives=int(true.sum()), predictions=int(seen.sum()), tp=tp, fp=fp, fn=fn,
                precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1), f1=2*tp/max(2*tp+fp+fn,1),
                mean_positive_iou=float(iou.mean()) if len(iou) else 0.,
                centroid_mae_px=float(errs.mean()) if len(errs) else None)


@torch.inference_mode()
def infer(net, rgb, ids, style='clean'):
    net.eval()
    pred = []
    for i in ids.split(48):
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            pred.append(net(stress(rgb[i].float()/255, style)).float().sigmoid())
    return torch.cat(pred)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('dataset','masks','resets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--epochs',type=int,default=18)
    p.add_argument('--seed',type=int,default=943)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(a.seed); torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    rgb, masks, meta=read_data(a.dataset,a.masks,a.resets)
    groups={k:torch.as_tensor(np.flatnonzero(meta['split']==i),device=DEVICE) for k,i in SPLITS.items()}
    reset=torch.as_tensor(meta['frame']==0,device=DEVICE)
    fit=groups['fit']; val=groups['validation']; test=groups['test']
    net=Segmenter().to(device=DEVICE,memory_format=torch.channels_last)
    optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0003)
    steps_per_epoch=(len(fit)+47)//48
    sched=torch.optim.lr_scheduler.OneCycleLR(optim,max_lr=.002,total_steps=steps_per_epoch*a.epochs,pct_start=.12)
    best=-1.
    for epoch in range(1,a.epochs+1):
        net.train(); loss_total=torch.zeros((),device=DEVICE)
        chosen=torch.multinomial(1.+reset[fit].float()*7.,len(fit),replacement=True)
        for step, sel in enumerate(fit[chosen].split(48)):
            x=appearance(rgb[sel].float()/255, 1.)
            y=(masks[sel].float()>0).float()
            if step%2:
                x,y=x.flip((-1,)),y.flip((-1,))
            optim.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE,dtype=torch.bfloat16):
                z=net(x).float()
                s=z.sigmoid()
                n=y.sum((1,2)).clamp_min(1.)
                wb=(2400./n).clamp(1.,30.)
                bce=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*(1.+(wb[:,None,None]-1.)*y)).mean()
                dice=(1.-(2.*(s*y).sum((1,2))+1.)/(s.sum((1,2))+n+1.)).mean()
                loss=bce+dice
            loss.backward();optim.step();sched.step();loss_total+=loss.detach()
        scores=[]
        for style in ('clean','channel_mix','dim_cool'):
            pred=infer(net,rgb,val,style)
            scores.append([set_stats(pred,masks[val],float(t)) for t in (.35,.50,.65,.80)])
        rank=[sum((s[j]['f1']+s[j]['mean_positive_iou'])/2 for s in scores)/len(scores) for j in range(4)]
        j=int(np.argmax(rank));threshold=(.35,.50,.65,.80)[j]
        if rank[j]>best:
            best=rank[j]
            torch.save(dict(state=net.state_dict(),threshold=threshold,epoch=epoch,validation_score=best),a.out/'segmenter.pt')
        print(json.dumps(dict(epoch=epoch,loss=float(loss_total/steps_per_epoch),val_score=rank[j],threshold=threshold,
                              clean=scores[0][j],best=best)),flush=True)
    ck=torch.load(a.out/'segmenter.pt',weights_only=True);net.load_state_dict(ck['state'])
    metrics={}; arrays={**meta}
    for style in ('clean','channel_mix','dim_cool'):
        ids=torch.arange(len(rgb),device=DEVICE) if style=='clean' else torch.cat([val,test])
        found=np.zeros(len(rgb),bool); feats=np.zeros((len(rgb),6),np.float32)
        stats={k:[] for k in ('val','test','test_reset')}
        for batch in ids.split(120):
            pred=infer(net,rgb,batch,style); seen, feat, _=geometry(pred,ck['threshold']); ii=batch.cpu().numpy()
            found[ii]=seen.cpu().numpy();feats[ii]=feat.cpu().numpy()
            for k, keep in {'val':meta['split'][ii]==1,'test':meta['split'][ii]==2,
                            'test_reset':(meta['split'][ii]==2)&(meta['frame'][ii]==0)}.items():
                if keep.any():stats[k].append((pred[keep].half().cpu(),masks[batch[keep]].cpu()))
        metrics[style]={k:set_stats(torch.cat([x[0] for x in rows]).to(DEVICE),
                                   torch.cat([x[1] for x in rows]).to(DEVICE),ck['threshold']) for k,rows in stats.items()}
        arrays[style+'_seen']=found; arrays[style+'_features']=feats
    np.savez_compressed(a.out/'detections.npz',**arrays)
    (a.out/'segmentation_metrics.json').write_text(json.dumps(dict(selected_epoch=ck['epoch'],threshold=ck['threshold'],results=metrics),indent=2)+'\n')
    print(json.dumps(metrics),flush=True)


if __name__=='__main__':
    main()
