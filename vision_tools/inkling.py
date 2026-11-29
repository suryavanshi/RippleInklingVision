"""Load only the pinned BF16 Inkling2 backbone; never its language model."""
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from hf_model.inkling import InklingTower,InklingProjector
from hf_model.image_processing_ripple_vision import RippleVisionImageProcessor
from upstream.configuration_ricursive import RicursiveConfig
from upstream.modeling_ricursive import RicursiveForCausalLM
from .model import RippleVision

REPO='thinkingmachines/Inkling-2-Small'
REVISION='1df2d97d45210d94f781f42a6521392e5a539e46'
ROOT=Path('/work/encoders/inkling2-tower')


def processor():
    return RippleVisionImageProcessor(patch_size=20,merge_kernel_size=2,max_image_tokens=1024,
        max_long_side=1280,padding_value=-1,alpha_checkerboard=True)


def load_tower(device):
    marker=json.loads((ROOT/'complete.json').read_text())
    assert marker['revision']==REVISION and marker['passed']
    raw=json.loads((ROOT/'config.json').read_text())
    tower=InklingTower(raw,dtype=torch.bfloat16)
    tower.load_state_dict(load_file(str(ROOT/'vision.safetensors')),strict=True)
    return tower.to(device).eval().requires_grad_(False),processor()


def load(model_path,device):
    config=RicursiveConfig.from_pretrained(model_path)
    llm,loading=RicursiveForCausalLM.from_pretrained(model_path,config=config,torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,device_map={'':device},output_loading_info=True)
    assert not loading['missing_keys'] and not loading['unexpected_keys'] and not loading.get('mismatched_keys'),loading
    tower,image_processor=load_tower(device)
    projector=InklingProjector(output_size=config.hidden_size).to(device)
    model=RippleVision(llm,tower,projector)
    assert sum(p.numel() for p in model.projector.parameters())==44838656
    return model,image_processor
