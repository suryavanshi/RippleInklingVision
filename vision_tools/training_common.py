"""Shared Inkling alignment geometry and mutation probes."""
import hashlib
import math
import torch
from .data import QADataset


def validation_rounds(length,world,rank):
    if length<1 or world<1 or not 0<=rank<world:raise ValueError('Invalid validation geometry')
    return [(index if index<length else 0,index<length)
            for index in range(rank,math.ceil(length/world)*world,world)]


def fingerprint(module):
    digest = hashlib.sha256()
    for name, parameter in module.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().reshape(-1)[:16].float().cpu().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def text_probe(model, tokenizer, device):
    model.llm.eval()
    ids = tokenizer('What is 2 + 2?', return_tensors='pt').input_ids.to(device)
    return model.llm(input_ids=ids, use_cache=False, logits_to_keep=1).logits.float().cpu()


def image_token_count(width, height, budget=1024, side=1280, patch_size=20):
    factor = patch_size * 2
    scale = min(1., math.sqrt(budget * 4 / (max(1., width // patch_size) * max(1., height // patch_size))),
                side / width, side / height)
    w, h = max(1, int(width * scale)), max(1, int(height * scale))
    while math.ceil(w / factor) * math.ceil(h / factor) > budget:
        if w >= h and w > factor:
            w = (math.ceil(w / factor) - 1) * factor; h = max(1, min(h, round(w * height / width)))
        elif h > factor:
            h = (math.ceil(h / factor) - 1) * factor; w = max(1, min(w, round(h * width / height)))
        else: raise ValueError('Invalid token budget')
    return math.ceil(w / factor) * math.ceil(h / factor)


class LengthAwareDataset(QADataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lengths = [image_token_count(row['image_width'], row['image_height'],
            self.processor.max_image_tokens, self.processor.max_long_side, self.processor.patch_size)
            + row['question_tokens'] + row['answer_tokens'] + 32 for row in self.rows]
