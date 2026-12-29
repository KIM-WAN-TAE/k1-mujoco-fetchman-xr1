"""K1 navigation adaptation of the authors' released FetchMan vision and DiT weights."""
from collections import deque
from pathlib import Path
import json

import torch
from torch import nn

from algorithms.dit_transformer import DiTPolicyCrossAttn
from dino_walk_policy import FrozenDINO

ARCH='k1_official_fetchman_body_command_v1'
HORIZON=8
DENOISE=4


class OfficialBodyPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fusion=int(config['observation_dim'])
        self.image=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,self.fusion),nn.GELU(),
                                  nn.Linear(self.fusion,self.fusion),nn.LayerNorm(self.fusion))
        self.view=nn.Parameter(torch.zeros(2,self.fusion))
        self.state=nn.Sequential(nn.LayerNorm(28),nn.Linear(28,self.fusion),nn.LayerNorm(self.fusion))
        self.goal=nn.Embedding(2,self.fusion)
        self.flow=DiTPolicyCrossAttn(in_dim=3,kv_dim=self.fusion,horizon=int(config['prediction_horizon']),
            hidden_dim=int(config['hidden_dim']),num_heads=int(config['num_heads']),
            num_layers=int(config['num_layers']),dropout=float(config['attention_dropout']),
            time_embed_dim=int(config.get('unet_step_dim',128)))
        self.fuse=nn.Sequential(nn.LayerNorm(self.fusion*3),nn.Linear(self.fusion*3,256),nn.GELU(),
                                 nn.LayerNorm(256))
        self.anchor=nn.Linear(256,HORIZON*3)
        self.done=nn.Linear(256,1)
        self.direction=nn.Linear(256,9)
        self.spatial=None
        if config.get('k1_spatial_refinement_v1',False):
            self.spatial=nn.Sequential(nn.LayerNorm(self.fusion*5),nn.Linear(self.fusion*5,256),
                           nn.GELU(),nn.Linear(256,HORIZON*3+2))
            with torch.no_grad():
                self.spatial[-1].weight.zero_()
                self.spatial[-1].bias.zero_()
                self.spatial[-1].bias[-1]=-1.
        self.register_buffer('state_mean',torch.zeros(28))
        self.register_buffer('state_std',torch.ones(28))

    def features(self, visual, proprio, goal):
        x=self.image(visual.float())+self.view[None,:,None,:]
        s=self.state(((proprio-self.state_mean)/self.state_std).clamp(-8,8))+self.goal(goal)
        core=torch.cat((x.flatten(1,2),s[:,None,:]),1)
        h=self.fuse(torch.cat((x[:,0].mean(1),x[:,1].mean(1),s),-1))
        anchor=self.anchor(h).view(-1,HORIZON,3)
        done=self.done(h).flatten()
        if self.spatial is not None:
            # Preserve patch position rather than averaging away small lateral
            # shelf/box shifts. Only head-camera tokens and proprio enter here.
            grid=x[:,:,1:].reshape(len(x),2,3,4,self.fusion)
            columns=grid.mean(2)
            left_right=(columns[:,:,0]+columns[:,:,1]-columns[:,:,2]-columns[:,:,3])*.5
            center_edges=(columns[:,:,1]+columns[:,:,2]-columns[:,:,0]-columns[:,:,3])*.5
            latent=torch.cat((left_right[:,0],left_right[:,1],center_edges[:,0],
                              x[:,0,0]-x[:,1,0],s),-1)
            result=self.spatial(latent)
            blend=result[:,-1].sigmoid()
            delta=result[:,:HORIZON*3].reshape(-1,HORIZON,3).tanh()
            anchor=anchor+.39*delta*blend[:,None,None]
            done=done+2.4*result[:,-2].tanh()*blend
        return core,anchor.tanh(),done,self.direction(h)

    def predict(self,memory,mu):
        x=mu
        for i in range(DENOISE):
            t=torch.full((len(x),),i/DENOISE,device=x.device,dtype=x.dtype)
            x=x+self.flow(x,t,memory)/DENOISE
        return x.clamp(-1,1)

    @torch.no_grad()
    def warm_start(self, weights):
        self.image.load_state_dict({k.removeprefix('encoder.adapter.'):v for k,v in weights.items()
                                     if k.startswith('encoder.adapter.')},strict=True)
        views=[(k,v) for k,v in weights.items() if k.startswith('encoder.view_tokens.')]
        head=next(v for k,v in views if 'head_image' in k).reshape(-1)
        # Target videos contain two temporal head views, not the G1 head and wrist pair.
        self.view.copy_(head.expand_as(self.view))
        original={k.removeprefix('flow_model.'):v for k,v in weights.items() if k.startswith('flow_model.')}
        original['input_proj.weight']=original['input_proj.weight'][:,:3].contiguous()
        original['output_proj.weight']=original['output_proj.weight'][:3].contiguous()
        original['output_proj.bias']=original['output_proj.bias'][:3].contiguous()
        self.flow.load_state_dict(original,strict=True)


def export_encoder(config,weights,path):
    from transformers import AutoConfig, AutoModel
    c=dict(config['dino_config'])
    model=AutoModel.from_config(AutoConfig.for_model(c.pop('model_type'),**c))
    body={k.removeprefix('encoder.backbone.'):v for k,v in weights.items() if k.startswith('encoder.backbone.')}
    model.load_state_dict(body,strict=True)
    model.save_pretrained(path,safe_serialization=True)


def load_release(path):
    c=json.loads((path/'flags.json').read_text())['agent']
    model=torch.load(path/'model.ckpt',map_location='cpu',weights_only=True,mmap=True)
    source={k.replace('._orig_mod.', '.').removeprefix('_orig_mod.'):v for k,v in model['state_dict'].items()}
    return c,source


class OfficialRuntime(nn.Module):
    def __init__(self, ck, encoder:Path):
        super().__init__()
        if ck.get('architecture')!=ARCH:
            raise ValueError('Wrong FetchMan adaptation architecture')
        self.vision=FrozenDINO(encoder)
        self.head=OfficialBodyPolicy(ck['official_config'])
        self.head.load_state_dict(ck['model'],strict=True)
        self.frames=deque(maxlen=7)
        self.last_motion_sequence=None

    def embed(self,x):
        for a,b in reversed(self.frames):
            if a is x:
                return b
        y=self.vision(x)
        self.frames.append((x,y))
        return y

    @torch.no_grad()
    def forward(self,current,previous,state,goal):
        x=torch.stack((self.embed(current),self.embed(previous)),dim=1)
        with torch.autocast(state.device.type,dtype=torch.bfloat16,enabled=state.is_cuda):
            mem,mu,logits,direction=self.head.features(x,state,goal)
            seq=self.head.predict(mem,mu)
        seq=torch.where((logits.sigmoid()>=.78)[:,None,None],torch.zeros_like(seq),seq).float()
        self.last_motion_sequence=seq
        return direction.float(),seq[:,0],logits.float()
