"""Inference using only the self-contained HF checkpoint and public auto classes."""
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


def predict(checkpoint, image_path, question, max_new_tokens=512):
    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, trust_remote_code=True,
        torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, low_cpu_mem_usage=True).eval()
    with Image.open(image_path) as image:
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image.convert("RGB")}, {"type": "text", "text": question}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt").to("cuda:0")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                   pad_token_id=processor.tokenizer.pad_token_id)
    return processor.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
