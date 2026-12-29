"""Random-initialized rolling GOAL model with original color RGB plus a binary mask."""
import torch
from torch import nn
from torch.nn import functional as F

ARCH='k1_rgb_mask_dino_rolling_from_scratch_v1'
H,W=120,160
OFFSETS=(.18,.36,.54)


def conv(a,b,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class FreshRolling(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.image=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,48),nn.GELU())
        self.mask=nn.Sequential(nn.AdaptiveAvgPool2d((12,16)),nn.Flatten(),nn.Linear(192,80),nn.LayerNorm(80),nn.GELU())
        width=2*13*48+2*80+28
        self.fuse=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,256),nn.GELU(),nn.Dropout(.06),
                                nn.Linear(256,192),nn.LayerNorm(192),nn.GELU())
        self.path=nn.Linear(192,12); self.shelf=nn.Linear(192,5);self.phase=nn.Linear(192,7)
        self.register_buffer('mean',torch.zeros(28));self.register_buffer('std',torch.ones(28))

    def forward(self,vision,prop,mask):
        # Full-color image tokens are untouched. Carton masks are a separate input.
        v=self.image(vision.float()).flatten(1)
        m=self.mask(mask.flatten(0,1).float()/255.).reshape(len(vision),-1)
        st=((prop.float()-self.mean)/self.std).clamp(-7,7)
        y=self.fuse(torch.cat((v,m,st),1))
        return self.path(y).reshape(len(vision),3,4),self.shelf(y),self.phase(y)


def pack_observation(rgb,mask):
    """The independent mask branch sees the raster, not a projected location."""
    return mask[:,None].byte()*255


def bound_plan(plan):
    norms=plan[:,:,:2].norm(dim=-1,keepdim=True)
    distance=plan.new_tensor(OFFSETS).view(1,3,1)
    return torch.cat((plan[:,:,:2]*(distance/norms.clamp_min(1.e-6)).clamp_max(1.),plan[:,:,2:]),2)
