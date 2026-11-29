"""Image-aware Ripple chat formatting, token expansion, and generation collation."""
import torch
from transformers import ProcessorMixin
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import load_image

from .image_processing_ripple_vision import RippleVisionImageProcessor


class RippleVisionProcessor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, image_processor, tokenizer, chat_template=None, **kwargs):
        super().__init__(image_processor, tokenizer, chat_template=chat_template or tokenizer.chat_template)

    @property
    def model_input_names(self):
        return ["input_ids", "attention_mask", "image_mask", "pixel_values", "grid_thws", "image_batch_indices"]

    def __call__(self, text=None, images=None, return_tensors="pt", padding=True,
                 max_image_tokens=None, max_long_side=None, **kwargs):
        if return_tensors != "pt":
            raise ValueError("Use return_tensors='pt'")
        if text is None:
            raise ValueError("Pass formatted text, or use apply_chat_template")
        texts = [text] if isinstance(text, str) else list(text)
        images = [] if images is None else list(images) if isinstance(images, (list, tuple)) else [images]
        counts = [value.count("<image>") for value in texts]
        if sum(counts) != len(images):
            raise ValueError("The number of <image> placeholders must equal the number of images")
        visual = self.image_processor(images, return_tensors="pt", max_image_tokens=max_image_tokens,
                                       max_long_side=max_long_side) if images else {}
        rows, masks, assignments = [], [], []
        image_index = 0
        for batch_index, value in enumerate(texts):
            ids, mask = [], []
            parts = value.split("<image>")
            for index, part in enumerate(parts):
                chunk = self.tokenizer.encode(part, add_special_tokens=False)
                ids.extend(chunk)
                mask.extend([False] * len(chunk))
                if index < len(parts) - 1:
                    n = int(visual["grid_thws"][image_index, 1:].prod().item() // self.image_processor.merge_kernel_size ** 2)
                    ids.extend([0] * n)
                    mask.extend([True] * n)
                    assignments.append(batch_index)
                    image_index += 1
            rows.append(ids)
            masks.append(mask)
        if not rows or any(not r for r in rows):
            raise ValueError("Empty prompts are not supported")
        size = max(map(len, rows))
        if not padding and any(len(r) != size for r in rows):
            raise ValueError("A tensor batch of unequal lengths requires padding=True")
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        ids, masks_out, attention = [], [], []
        for row, mask in zip(rows, masks):
            n = size - len(row)
            # Left padding is required for batched decoder-only generation.
            ids.append([pad] * n + row)
            masks_out.append([False] * n + mask)
            attention.append([0] * n + [1] * len(row))
        output = {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(attention)}
        if images:
            output.update(visual)
            output["image_mask"] = torch.tensor(masks_out, dtype=torch.bool)
            output["image_batch_indices"] = torch.tensor(assignments)
        return BatchFeature(output)

    def apply_chat_template(self, conversation, chat_template=None, tokenize=False,
                            return_dict=False, return_tensors="pt", **kwargs):
        batched = bool(conversation and isinstance(conversation[0], (list, tuple)))
        conversations = conversation if batched else [conversation]
        images, normalized = [], []
        for messages in conversations:
            output = []
            for message in messages:
                item = dict(message)
                content = item.get("content", "")
                if isinstance(content, list):
                    parts = []
                    for block in content:
                        if block["type"] == "text":
                            parts.append(block["text"])
                        elif block["type"] in ("image", "image_url"):
                            value = block.get("image", block.get("url", block.get("image_url")))
                            if isinstance(value, dict):
                                value = value["url"]
                            images.append(load_image(value))
                            parts.append("<image>\n")
                        else:
                            raise ValueError("Only text and still images are supported")
                    item["content"] = "".join(parts)
                output.append(item)
            normalized.append(output)
        image_kwargs = {key: kwargs.pop(key) for key in ["max_image_tokens", "max_long_side"] if key in kwargs}
        padding = kwargs.pop("padding", True)
        rendered = self.tokenizer.apply_chat_template(
            normalized if batched else normalized[0], tokenize=False,
            chat_template=chat_template or self.chat_template, **kwargs)
        if not tokenize:
            return rendered
        encoded = self(text=rendered, images=images, return_tensors=return_tensors,
                       padding=padding, **image_kwargs)
        return encoded if return_dict else encoded["input_ids"]

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)


RippleVisionProcessor.register_for_auto_class()
