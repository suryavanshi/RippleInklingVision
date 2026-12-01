"""FSDP the frozen Ripple decoder; keep only the small projector replicated."""
from functools import partial
import json

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import load_file

from upstream.configuration_ricursive import RicursiveConfig
from upstream.modeling_ricursive import RicursiveForCausalLM, RicursiveDecoderLayer
from hf_model.inkling import InklingProjector
from .inkling import load_tower
from .model import RippleVision


def load(model_path, device, checkpoint=None):
    config = RicursiveConfig.from_pretrained(model_path)
    # Never stage the whole 65B decoder on an 80GB GPU. Each rank loads on CPU;
    # FSDP transfers and shards one decoder block at a time during construction.
    llm, info = RicursiveForCausalLM.from_pretrained(model_path, config=config,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={'': 'cpu'},
        output_loading_info=True)
    assert not info['missing_keys'] and not info['unexpected_keys'] and not info.get('mismatched_keys'), info
    llm.requires_grad_(False)
    llm.model.fsdp_clone_value_residual=True
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    embeddings = llm.model.embed_tokens.to(device)
    llm.lm_head.to(device)
    llm.model = FSDP(llm.model, device_id=device,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={RicursiveDecoderLayer}),
        ignored_modules=[embeddings], use_orig_params=False, limit_all_gathers=True,
        sharding_strategy=ShardingStrategy.FULL_SHARD)
    # Embedding lookup is outside the decoder's forward. Its ignored, frozen
    # matrix stays replicated; otherwise accessing an FSDP shard here is invalid.
    tower, processor = load_tower(device)
    projector = InklingProjector(output_size=config.hidden_size).to(device)
    if checkpoint:
        projector.load_state_dict(load_file(str(checkpoint / 'projector.safetensors')), strict=True)
    model = RippleVision(llm, tower, projector)
    assert sum(parameter.numel() for parameter in projector.parameters()) == 44838656
    model.projector = DDP(projector, device_ids=[device.index], broadcast_buffers=False)
    return model, projector, processor


def optimizer_for(projector, learning_rate=5e-4):
    # Preserve HF Trainer's two groups and parameter order so the original Adam
    # moments load directly; the frozen model is never in the optimizer.
    decay, no_decay = [], []
    for name, parameter in projector.named_parameters():
        (no_decay if name.startswith('pre_norm.') or name.endswith('.bias') else decay).append(parameter)
    return torch.optim.AdamW([{'params': decay}, {'params': no_decay}],
                            lr=learning_rate, betas=(.9, .999), eps=1e-8, weight_decay=0.)


def load_optimizer(optimizer, path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if len(saved['param_groups']) != len(optimizer.param_groups):
        raise RuntimeError('Optimizer group count changed')
    for old, new in zip(saved['param_groups'], optimizer.param_groups):
        if len(old['params']) != len(new['params']): raise RuntimeError('Optimizer parameter count changed')
        for identifier, parameter in zip(old['params'], new['params']):
            moments = saved['state'].get(identifier, {})
            for name in ['exp_avg', 'exp_avg_sq']:
                if name in moments and moments[name].shape != parameter.shape:
                    raise RuntimeError('Optimizer moment shape/order changed')
    optimizer.load_state_dict(saved)
