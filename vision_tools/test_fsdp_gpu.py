"""Multi-GPU parity gate for the exact frozen-FSDP/trainable-DDP arrangement."""
from copy import deepcopy
from functools import partial
import json
import os

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel as DDP
from PIL import Image

from hf_model.inkling import InklingTower, InklingProjector
from upstream.configuration_ricursive import RicursiveConfig
from upstream.modeling_ricursive import RicursiveForCausalLM, RicursiveDecoderLayer
from .model import RippleVision
from .inkling import processor
from .data import encode, Collator
from .test_hf import HuggingFaceTests
from .training_common import fingerprint


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank); device = torch.device('cuda', rank)
    dist.init_process_group('nccl', device_id=device)
    HuggingFaceTests.setUpClass(); torch.manual_seed(42)
    config = RicursiveConfig(**HuggingFaceTests.text_config)
    vision_config = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, mlp_ratio=2.,
        posemb_grid_size=4, native_patch_size=20, adapter_merge_size=2, layer_norm_eps=1e-5,
        projection_hidden_dim=128, projector_bias=False)
    original = RippleVision(RicursiveForCausalLM(config).bfloat16(),
        InklingTower(vision_config, dtype=torch.bfloat16), InklingProjector(32, 64, 32))
    reference = deepcopy(original).to(device)
    original.llm.model.embed_tokens.to(device); original.llm.lm_head.to(device)
    original.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    original.llm.model.fsdp_clone_value_residual=True
    original.llm.model = FSDP(original.llm.model, device_id=device,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={RicursiveDecoderLayer}),
        ignored_modules=[original.llm.model.embed_tokens], use_orig_params=False,
        sharding_strategy=ShardingStrategy.FULL_SHARD, limit_all_gathers=True)
    original.vision.to(device); original.projector.to(device)
    projector = original.projector
    original.projector = DDP(projector, device_ids=[rank], broadcast_buffers=False)
    row = encode(HuggingFaceTests.tokenizer, 'What color?', 'red' if rank % 2 else 'blue', 6)
    row.update(processor()(Image.new('RGB', (80, 120), 'red' if rank % 2 else 'blue')))
    batch = {key: value.to(device) for key, value in Collator(HuggingFaceTests.tokenizer.pad_token_id)([row]).items()}
    before = fingerprint(original.llm)
    original.train(); reference.train()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        actual = original(**batch)['loss']; expected = reference(**batch)['loss']
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    actual.backward(); expected.backward()
    for parameter, target in zip(projector.parameters(), reference.projector.parameters()):
        dist.all_reduce(target.grad); target.grad.div_(dist.get_world_size())
        torch.testing.assert_close(parameter.grad, target.grad, rtol=.03, atol=3e-4)
    assert all(p.grad is None and not p.requires_grad for p in original.llm.parameters())
    assert all(p.grad is None and not p.requires_grad for p in original.vision.parameters())
    assert fingerprint(original.llm) == before
    norm = sum(p.grad.float().square().sum().item() for p in projector.parameters()) ** .5
    assert 0 < norm < float('inf')
    if rank == 0: print(json.dumps({'frozen_fsdp_ddp_parity': 'passed', 'projector_grad_norm': norm}), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__': main()
