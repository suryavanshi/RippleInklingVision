"""Standalone Inkling-2 ViT and an equal-budget Ripple alignment projector."""
from types import SimpleNamespace

import torch
from torch import nn

from .inkling2_vision import Inkling2VisionBackbone


class InklingTower(nn.Module):
    def __init__(self,raw,dtype=None):
        super().__init__()
        values=dict(raw)
        values.update(model_type='inkling2_vision',merge_kernel_size=[2,2],patch_size=20)
        values.setdefault('native_patch_size',20)
        values.setdefault('adapter_merge_size',2)
        self.config=SimpleNamespace(**values)
        self.backbone=Inkling2VisionBackbone(self.config,dtype=dtype or torch.get_default_dtype())
        for name in ['position_embedding','class_embedding','cls_position_embedding']:
            nn.init.normal_(getattr(self.backbone.embeddings,name),std=.02)

    @property
    def dtype(self):return next(self.parameters()).dtype

    def forward(self,pixel_values,grid_thws):
        outputs=[]
        grids=grid_thws.tolist()
        if any(t!=1 or h%2 or w%2 or h<2 or w<2 for t,h,w in grids):
            raise ValueError('Inkling still images require even positive native patch grids')
        counts=[h*w for _,h,w in grids]
        if sum(counts)!=pixel_values.shape[0]:raise ValueError('Packed pixels/grid mismatch')
        if tuple(pixel_values.shape[1:])!=(3,20,20):raise ValueError('Expected native 20px RGB patches')
        for (_,height,width),patches in zip(grids,pixel_values.split(counts)):
            native=patches.permute(0,2,3,1).reshape(height*width,-1).to(self.dtype)
            hidden=self.backbone(native,height=height,width=width)
            merged=hidden.reshape(height//2,2,width//2,2,self.config.hidden_size)
            outputs.append(merged.permute(0,2,1,3,4).reshape(-1,4,self.config.hidden_size))
        return outputs


class InklingProjector(nn.Module):
    def __init__(self,feature_size=1024,hidden_size=4864,output_size=5120,eps=1e-5):
        super().__init__()
        self.pre_norm=nn.LayerNorm(feature_size,eps=eps)
        self.proj=nn.Sequential(nn.Linear(feature_size*4,hidden_size),nn.GELU(),
                                nn.Linear(hidden_size,output_size))

    def forward(self,features):
        return [self.proj(self.pre_norm(item).reshape(item.shape[0],-1)) for item in features]
