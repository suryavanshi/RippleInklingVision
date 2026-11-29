"""A standard causal generation model with image features inserted at prefill."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_ripple_vision import RippleVisionConfig
from .modeling_ricursive import RicursiveForCausalLM, RicursiveModel, RicursivePreTrainedModel, _cache_seq_length
from .inkling import InklingTower,InklingProjector
# Transformers 4.x copies direct dependencies into its local remote-code cache.
from .inkling2_vision import Inkling2VisionBackbone


class RippleVisionForConditionalGeneration(RicursiveForCausalLM):
    config_class = RippleVisionConfig
    _no_split_modules = ['RicursiveDecoderLayer', 'Inkling2VisionLayer', 'InklingProjector']
    _keep_in_fp32_modules_strict = ["projector"]

    def __init__(self, config):
        # Decoder keys remain model.* / lm_head.*, allowing lossless reuse of base shards.
        RicursivePreTrainedModel.__init__(self, config)
        self.model = RicursiveModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        raw = config.vision_config
        self.vision_tower=InklingTower(raw)
        self.projector=InklingProjector(raw['hidden_size'],config.projector_hidden_size,config.hidden_size)
        self.post_init()
        if config.freeze_towers:
            self.model.requires_grad_(False)
            self.lm_head.requires_grad_(False)
            self.vision_tower.requires_grad_(False)
        self.vision_tower.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.config.freeze_towers:
            self.vision_tower.eval()
        return self

    def image_embeddings(self, pixel_values, grid_thws):
        vision_device = next(self.vision_tower.parameters()).device
        context = torch.no_grad() if self.config.freeze_towers else nullcontext()
        with context:
            features = self.vision_tower(pixel_values.to(device=vision_device, dtype=self.vision_tower.dtype),
                                         grid_thws.to(vision_device))
        parameter = next(self.projector.parameters())
        features = [x.to(device=parameter.device, dtype=parameter.dtype) for x in features]
        projected = torch.cat(self.projector(features), dim=0)
        return projected / self.config.projector_output_divisor

    def embed_images(self, input_ids, image_mask, pixel_values, grid_thws, image_batch_indices=None):
        if image_mask is None or grid_thws is None:
            raise ValueError("pixel_values requires image_mask and grid_thws from the processor")
        embeddings = self.get_input_embeddings()(input_ids)
        image_mask = image_mask.to(device=embeddings.device, dtype=torch.bool)
        if image_mask.shape != input_ids.shape:
            raise ValueError("image_mask must have the same shape as input_ids")
        counts = grid_thws[:, 1:].prod(-1) // 4  # Temporal pooling yields one spatial grid per image.
        if int(counts.sum()) != int(image_mask.sum()):
            raise ValueError("Visual token counts disagree with the image mask")
        if image_batch_indices is not None:
            expected = torch.zeros(input_ids.shape[0], device=embeddings.device, dtype=torch.long)
            expected.index_add_(0, image_batch_indices.to(embeddings.device), counts.to(embeddings.device))
            if not torch.equal(expected, image_mask.sum(-1)):
                raise ValueError("Visual tokens are assigned to the wrong batch rows")
        visual = self.image_embeddings(pixel_values, grid_thws).to(embeddings)
        return embeddings.masked_scatter(image_mask.unsqueeze(-1), visual.reshape(-1))

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None, grid_thws=None,
                image_mask=None, image_batch_indices=None, inputs_embeds=None, labels=None,
                past_key_values=None, position_ids=None, cache_position=None, use_cache=None,
                num_items_in_batch=None, loss_only=False, **kwargs):
        if pixel_values is not None:
            if inputs_embeds is not None or input_ids is None:
                raise ValueError("Image prefill requires input_ids, without inputs_embeds")
            if (_cache_seq_length(past_key_values) or 0) > 0:
                raise ValueError("Images must be inserted before the KV cache is populated")
            inputs_embeds = self.embed_images(input_ids, image_mask, pixel_values, grid_thws, image_batch_indices)
            input_ids = None
        if position_ids is None and attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
            length = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
            position_ids = position_ids[:, -length:]
        if loss_only:
            if labels is None:
                raise ValueError("loss_only requires labels")
            hidden = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds,
                attention_mask=attention_mask, position_ids=position_ids, use_cache=False,
                return_dict=True).last_hidden_state
            target = labels[:, 1:]
            valid = target != -100
            logits = self.lm_head(hidden[:, :-1][valid]).float()
            loss = F.cross_entropy(logits, target[valid], reduction="sum")
            denominator = valid.sum() if num_items_in_batch is None else num_items_in_batch
            loss = loss / torch.as_tensor(denominator, device=loss.device).clamp_min(1)
            return CausalLMOutputWithPast(loss=loss)
        return super().forward(input_ids=input_ids, inputs_embeds=inputs_embeds,
            attention_mask=attention_mask, labels=labels, past_key_values=past_key_values,
            position_ids=position_ids, cache_position=cache_position, use_cache=use_cache,
            num_items_in_batch=num_items_in_batch, **kwargs)

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, pixel_values=None,
                grid_thws=None, image_mask=None, image_batch_indices=None, inputs_embeds=None, **kwargs):
        if pixel_values is not None and not kwargs.get("use_cache", True):
            raise ValueError("Multimodal generate requires use_cache=True")
        inputs = super().prepare_inputs_for_generation(input_ids, past_key_values=past_key_values,
                                                       inputs_embeds=inputs_embeds, **kwargs)
        if pixel_values is not None and (_cache_seq_length(past_key_values) or 0) == 0:
            inputs.update(pixel_values=pixel_values, grid_thws=grid_thws,
                          image_mask=image_mask, image_batch_indices=image_batch_indices)
        return inputs

    def _expand_inputs_for_generation(self, expand_size=1, is_encoder_decoder=False, input_ids=None, **kwargs):
        if expand_size != 1 and kwargs.get("pixel_values") is not None:
            # Packed patch tensors are not batch-major; vanilla repeat_interleave corrupts them.
            raise ValueError("Packed image generation currently supports num_beams=1, num_return_sequences=1")
        return super()._expand_inputs_for_generation(expand_size, is_encoder_decoder, input_ids, **kwargs)


RippleVisionForConditionalGeneration.register_for_auto_class("AutoModelForCausalLM")
