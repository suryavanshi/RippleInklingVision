"""Frozen towers and a trainable two-layer visual projector."""
import json
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

class RippleVision(nn.Module):
    def __init__(self, llm, vision, projector):
        super().__init__()
        self.llm, self.vision = llm, vision
        # Trainer aligns tokenizer EOS/PAD fields on its wrapper config. Keep the
        # original reader's generation configuration independent of that bookkeeping.
        self.config = deepcopy(llm.config)
        self.llm.requires_grad_(False)
        self.vision.requires_grad_(False)
        assert vision.config.model_type == 'inkling2_vision'
        self.is_packed = True
        self.projector = projector
        self.vision.eval()

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()
        return self

    def image_embeddings(self, pixel_values, grid_thws=None):
        # Only the frozen ViT runs without autograd. Ripple MUST propagate input gradients.
        with torch.no_grad():
            if self.is_packed:
                features = self.vision(pixel_values=pixel_values.to(self.vision.dtype), grid_thws=grid_thws)
            else:
                features = self.vision(pixel_values=pixel_values.to(self.vision.dtype)).last_hidden_state
        if self.is_packed:
            projected = torch.cat(self.projector([x.float() for x in features]), dim=0)
        else:
            projected = self.projector(features.float())
        # Ripple scales ALL supplied inputs_embeds in its forward; avoid scaling visual
        # features by sqrt(5120) a second time. Text embeddings follow the original path.
        scale = getattr(self.llm.config, "embed_scale", None) or 1.0
        return (projected / scale).to(self.llm.dtype)

    def embed(self, input_ids, image_mask, pixel_values, grid_thws=None):
        embeds = self.llm.get_input_embeddings()(input_ids)
        visual = self.image_embeddings(pixel_values, grid_thws)
        counts = (grid_thws.prod(-1) // 4 if self.is_packed else
                  torch.full_like(image_mask.sum(-1), visual.shape[1]))
        assert torch.equal(image_mask.sum(-1), counts), "Wrong image token count"
        return embeds.masked_scatter(image_mask.unsqueeze(-1), visual.reshape(-1))

    def forward(self, input_ids, attention_mask, image_mask, pixel_values, labels=None, grid_thws=None, **kwargs):
        embeds = self.embed(input_ids, image_mask, pixel_values, grid_thws)
        hidden = self.llm.model(inputs_embeds=embeds, attention_mask=attention_mask,
                                use_cache=False, return_dict=True).last_hidden_state
        # Project only supervised answer positions into the 100k-token vocabulary.
        # This is the exact causal CE; it avoids allocating unused visual/prompt logits.
        target = labels[:, 1:]
        valid = target != -100
        logits = self.llm.lm_head(hidden[:, :-1][valid])
        loss = F.cross_entropy(logits.float(), target[valid])
        return {"loss": loss}

    def save_projector(self, path, metadata):
        from safetensors.torch import save_file
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.projector.state_dict().items()},
                  str(path / "projector.safetensors"))
        (path / "vision_config.json").write_text(json.dumps(metadata, indent=2))
