"""Assemble the HF inference wrapper from an immutable base and partial adapter."""
import json
from pathlib import Path

from accelerate import init_empty_weights
from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer

from hf_model.configuration_ripple_vision import RippleVisionConfig
from hf_model.modeling_ripple_vision import RippleVisionForConditionalGeneration
from hf_model.image_processing_ripple_vision import RippleVisionImageProcessor
from hf_model.processing_ripple_vision import RippleVisionProcessor
from .inkling import load, load_tower, REVISION
from .model import RippleVision
from hf_model.inkling import InklingProjector
from upstream.configuration_ricursive import RicursiveConfig
from upstream.modeling_ricursive import RicursiveForCausalLM
from .reference_protocol import sha256


def assemble(native, tokenizer):
    raw = native.llm.config.to_dict()
    for name in ['model_type', 'auto_map', 'architectures', 'vision_config', 'vision_encoder_type',
                 'projector_hidden_size', 'vision_revision']: raw.pop(name, None)
    raw['eos_token_id'] = tokenizer.eos_token_id
    raw['pad_token_id'] = tokenizer.pad_token_id
    config = RippleVisionConfig(vision_config=vars(native.vision.config),
        vision_encoder_type='inkling2', projector_hidden_size=native.projector.proj[0].out_features,
        vision_revision=REVISION, **raw)
    with init_empty_weights(): model = RippleVisionForConditionalGeneration(config)
    model.model = native.llm.model
    model.lm_head = native.llm.lm_head
    model.vision_tower = native.vision
    model.projector = native.projector
    if hasattr(native.llm,'hf_device_map'):
        model.hf_device_map={**native.llm.hf_device_map,'vision_tower':0,'projector':0}
    assert all(not parameter.is_meta for parameter in model.parameters())
    return model.eval().requires_grad_(False)


def load_checkpoint(base, checkpoint, device,model_parallel=False):
    checkpoint = Path(checkpoint)
    metadata = json.loads((checkpoint / 'vision_config.json').read_text())
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    assert metadata['vision_encoder_type'] == 'inkling2' and metadata['vision_revision'] == REVISION
    assert state['max_steps'] == 3126 and 0 < state['global_step'] <= state['max_steps']
    if model_parallel:
        llm,info=RicursiveForCausalLM.from_pretrained(base,config=RicursiveConfig.from_pretrained(base),
            torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,device_map='balanced',
            max_memory={i:int(torch.cuda.get_device_properties(i).total_memory*.85) for i in range(torch.cuda.device_count())},
            output_loading_info=True)
        assert not info['missing_keys'] and not info['unexpected_keys'] and not info.get('mismatched_keys')
        assert all(str(value) not in ['cpu','disk'] for value in llm.hf_device_map.values()),llm.hf_device_map
        tower,_=load_tower(device)
        native=RippleVision(llm,tower,InklingProjector(output_size=llm.config.hidden_size).to(device))
    else:native, _ = load(base, device)
    saved = load_file(str(checkpoint / 'projector.safetensors'))
    assert sum(value.numel() for value in saved.values()) == 44838656
    assert all(value.dtype == torch.float32 for value in saved.values())
    native.projector.load_state_dict(saved, strict=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    image_processor = RippleVisionImageProcessor.from_pretrained(checkpoint)
    assert image_processor.patch_size == 20 and image_processor.max_image_tokens == 1024
    assert image_processor.max_long_side == 1280 and image_processor.padding_value == -1
    # Allocate no second copy of the 65B decoder. Replace every meta module with
    # the strict-loaded pretrained components and the saved FP32 projector.
    model=assemble(native,tokenizer)
    provenance = {'kind': 'partial_training_checkpoint', 'training_step': state['global_step'],
        'planned_training_steps': state['max_steps'],
        'training_complete': state['global_step'] == state['max_steps'],
        'training_epoch':state.get('epoch'),
        'projector_sha256': sha256(checkpoint / 'projector.safetensors'),
        'trainer_state_sha256': sha256(checkpoint / 'trainer_state.json'),
        'base_config_sha256': sha256(Path(base) / 'config.json'),
        'base_revision': metadata['base_revision'], 'vision_revision': REVISION}
    return model, RippleVisionProcessor(image_processor, tokenizer), provenance
