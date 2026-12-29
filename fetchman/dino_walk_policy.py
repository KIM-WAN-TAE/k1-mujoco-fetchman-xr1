"""Frozen ViT plus conditional flow for a sensor-only K1 movement policy."""
from collections import deque
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ARCH = 'k1_fetchman_style_dino_flow_v1'
HORIZON = 4
PATCH_POOL = (3, 4)
STEPS = 4
NOISE_STD = .28
SPEED_SCALE = .75
YAW_SCALE = 2.65


def scale_tensor(device):
    return torch.tensor([SPEED_SCALE, SPEED_SCALE, YAW_SCALE], device=device)


class FrozenDINO(nn.Module):
    def __init__(self, encoder: Path):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(str(encoder),local_files_only=True)
        cfg = self.encoder.config
        if cfg.model_type not in ('dinov2','dinov3_vit'):
            raise ValueError('Expected a DINO ViT checkpoint')
        self.patch = int(cfg.patch_size)
        self.dim = int(cfg.hidden_size)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None],persistent=False)
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None],persistent=False)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        x=F.interpolate(x.float()/255.,size=(8*self.patch,11*self.patch),mode='bilinear',
                        align_corners=False,antialias=True)
        x=(x-self.mean)/self.std
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            y=self.encoder(pixel_values=x).last_hidden_state
        grid=y[:,-88:].float().transpose(1,2).reshape(len(x),self.dim,8,11)
        pooled=F.adaptive_avg_pool2d(grid,PATCH_POOL).flatten(2).transpose(1,2)
        return torch.cat((y[:,:1].float(),pooled),dim=1)


class MotionFlow(nn.Module):
    def __init__(self, image_dim=768, width=128):
        super().__init__()
        self.width=width
        self.image_dim=image_dim
        self.num_visual=2*(1+PATCH_POOL[0]*PATCH_POOL[1])
        self.image=nn.Sequential(nn.LayerNorm(image_dim),nn.Linear(image_dim,width))
        self.state=nn.Sequential(nn.Linear(28,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
        self.goal=nn.Embedding(2,width)
        self.pos=nn.Parameter(torch.randn(1,self.num_visual+2,width)*.018)
        layer=nn.TransformerEncoderLayer(width,4,width*3,.08,activation='gelu',batch_first=True,norm_first=True)
        self.context=nn.TransformerEncoder(layer,2,enable_nested_tensor=False,norm=nn.LayerNorm(width))
        self.mean_seq=nn.Linear(width,HORIZON*3)
        self.done=nn.Linear(width,1)
        self.direction=nn.Linear(width,9)
        self.action_input=nn.Linear(3,width)
        self.flow_pos=nn.Parameter(torch.randn(1,HORIZON,width)*.018)
        self.time=nn.Sequential(nn.Linear(3,width),nn.SiLU(),nn.Linear(width,width))
        self.cross=nn.MultiheadAttention(width,4,batch_first=True)
        self.velocity=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.SiLU(),nn.Linear(width*2,3))
        self.register_buffer('state_mean',torch.zeros(28))
        self.register_buffer('state_std',torch.ones(28))

    def base(self, features, state, goal):
        x=self.image(features.float().flatten(1,2))
        q=self.state(((state-self.state_mean)/self.state_std).clamp(-8,8))
        c=self.context(torch.cat((x,q[:,None,:],self.goal(goal)[:,None,:]),1)+self.pos)
        anchor=c[:,-2:].mean(1)
        return c,self.mean_seq(anchor).view(-1,HORIZON,3).tanh(),self.done(anchor).flatten(),self.direction(anchor)

    def field(self, c, x, time):
        t=self.time(torch.stack((time,torch.sin(time*torch.pi),torch.cos(time*torch.pi)),-1))
        z=self.action_input(x)+self.flow_pos+t[:,None,:]
        return self.velocity(z+self.cross(z,c,c,need_weights=False)[0])

    def roll(self, c, start):
        x=start
        for k in range(STEPS):
            t=torch.full((len(x),),k/STEPS,device=x.device,dtype=x.dtype)
            x=x+self.field(c,x,t)/STEPS
        return x.clamp(-1,1)


class DinoRuntime(nn.Module):
    def __init__(self, nav_checkpoint, encoder):
        super().__init__()
        if nav_checkpoint.get('architecture')!=ARCH or nav_checkpoint.get('horizon')!=HORIZON:
            raise ValueError('Invalid DINO movement checkpoint')
        self.vision=FrozenDINO(encoder)
        if self.vision.dim != nav_checkpoint['image_dim']:
            raise ValueError('Vision feature width differs from training')
        self.head=MotionFlow(image_dim=self.vision.dim)
        self.head.load_state_dict(nav_checkpoint['model'],strict=True)
        self.stop_action_mode=bool(nav_checkpoint.get('stop_action_mode',False))
        self.terminal=None
        if 'terminal_head' in nav_checkpoint:
            from motion_terminal_head import TerminalMotion
            self.terminal=TerminalMotion()
            self.terminal.load_state_dict(nav_checkpoint['terminal_head'],strict=True)
            self.phase_threshold=float(nav_checkpoint['terminal_phase_threshold'])
            if not 0.<self.phase_threshold<1.:
                raise ValueError('Invalid learned terminal phase threshold')
        self.last_phase_probability=None
        self.cache=deque(maxlen=7)
        self.last_motion_sequence=None

    def embed(self, x):
        for frame,z in reversed(self.cache):
            if frame is x:
                return z
        z=self.vision(x)
        self.cache.append((x,z))
        return z

    @torch.no_grad()
    def forward(self,current,previous,state,goal_id):
        c,mean,done,direction=self.head.base(torch.stack((self.embed(current),self.embed(previous)),dim=1),
                                            state,goal_id)
        seq=self.head.roll(c,mean)
        if self.terminal is not None:
            phase,near_stop,near_seq,_=self.terminal(c)
            self.last_phase_probability=phase.sigmoid()
            # Handover between learned heads, entirely from sensor-derived model features.
            use=(goal_id==0)&(self.last_phase_probability>=self.phase_threshold)
            seq=torch.where(use[:,None,None],near_seq,seq)
            done=torch.where(use,near_stop,done)
        if self.stop_action_mode:
            # STOP is a learned categorical action, decoded as an exactly zero motion chunk.
            seq=torch.where((done.sigmoid()>=.78)[:,None,None],torch.zeros_like(seq),seq)
        self.last_motion_sequence=seq
        # Receding horizon, same actuator command interface and 10 Hz clock as the CNN.
        return direction,seq[:,0],done
