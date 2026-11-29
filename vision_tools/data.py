import json
import io
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset


def encode(tokenizer, question, answer, image_tokens):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "<image>\n" + question}],
        tokenize=False, add_generation_prompt=True)
    before, after = prompt.split("<image>")
    left = tokenizer.encode(before, add_special_tokens=False)
    right = tokenizer.encode(after, add_special_tokens=False)
    # Use Ripple's exact end-of-turn token, rather than an unrelated EOS.
    response = tokenizer.encode(answer + "<|im_end|>", add_special_tokens=False)
    prefix = left + [0] * image_tokens + right
    return {"input_ids": prefix + response,
            "image_mask": [False] * len(left) + [True] * image_tokens + [False] * (len(right) + len(response)),
            "labels": [-100] * len(prefix) + response}


class QADataset(Dataset):
    def __init__(self, path, tokenizer, processor, image_tokens):
        self.rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
        self.tokenizer, self.processor, self.image_tokens = tokenizer, processor, image_tokens
        self.image_table = None
        if self.rows and "image_store" in self.rows[0]:
            import pyarrow as pa
            self.image_source = pa.memory_map(self.rows[0]["image_store"], "r")
            self.image_table = pa.ipc.open_file(self.image_source).read_all()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        source = row.get("image")
        if self.image_table is not None:
            source = io.BytesIO(self.image_table["image_bytes"][row["image_row"]].as_py())
        with Image.open(source) as image:
            pixels = self.processor(images=image, return_tensors="pt")
        tokens = int(pixels["grid_thws"].prod().item() // 4) if "grid_thws" in pixels else self.image_tokens
        item = encode(self.tokenizer, row["question"], row["answer"], tokens)
        if "grid_thws" in pixels:
            item.update(pixels)
        else:
            item["pixel_values"] = pixels["pixel_values"][0]
        return item


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, rows):
        size = max(len(x["input_ids"]) for x in rows)
        out = {}
        for key, pad, dtype in [("input_ids", self.pad_id, torch.long),
                                ("labels", -100, torch.long), ("image_mask", False, torch.bool)]:
            out[key] = torch.tensor([r[key] + [pad] * (size - len(r[key])) for r in rows], dtype=dtype)
        out["attention_mask"] = torch.tensor([[1] * len(r["input_ids"]) + [0] * (size - len(r["input_ids"]))
                                                for r in rows], dtype=torch.long)
        if "grid_thws" in rows[0]:
            out["pixel_values"] = torch.cat([r["pixel_values"] for r in rows])
            out["grid_thws"] = torch.cat([r["grid_thws"] for r in rows])
        else:
            out["pixel_values"] = torch.stack([r["pixel_values"] for r in rows])
        return out
