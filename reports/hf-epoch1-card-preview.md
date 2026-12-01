---
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
language:
- en
base_model:
- ricursiveAI/Ripple-65B-Preview
- thinkingmachines/Inkling-2-Small
tags:
- vision-language
- custom_code
- image-text-to-text
- projector-alignment
- experimental
- work-in-progress
---

# RippleInklingVision-65B

> **Very early checkpoint — work in progress.** This is the one-epoch, step-1,563 release. Performance is currently poor on document reading/OCR and synthetic perception. Expect incorrect answers, hallucinations and repetitive outputs. This is an experimental development checkpoint, not a production-ready VLM.

Training code, evaluation scripts and run documentation:
[suryavanshi/RippleInklingVision](https://github.com/suryavanshi/RippleInklingVision).

RippleInklingVision-65B adds image input to Ripple-65B-Preview using the frozen
Inkling-2 vision backbone and a trained **44,838,656-parameter projector**.
This repository contains the complete language model, ViT, projector, image
processor, tokenizer and Python implementation. Load with `trust_remote_code=True`.

![RippleInkling-65B architecture](architecture.svg)

## Architecture

| Component | Specification | Training |
|---|---|---|
| Language decoder | Ripple-65B-Preview, nominal 65B parameters, hidden size 5120 | Frozen BF16 |
| Vision backbone | Inkling-2 ViT, 292,041,728 parameters; 23 layers, 16 heads, width 1024 | Frozen BF16 |
| Visual patches | Native 20×20 RGB patches; 2×2 spatial merging | Up to 1024 visual tokens |
| Projector | LayerNorm(1024) → concatenate 4 patches → Linear(4096,4864) → GELU → Linear(4864,5120) | 44,838,656 parameters, FP32 master weights |

CLS participates in vision attention and is removed before projection. The
projected visual embeddings replace image placeholders in the language input.
They are divided by Ripple's embedding scale before insertion, because its
decoder applies the scale to all supplied input embeddings.

The tokenizer, chat template and end-of-turn token come from Ripple. Only the
vision backbone comes from Inkling-2; its language decoder and tokenizer are
not part of this model. Video and audio input are not implemented.

## Image processing

Images retain their aspect ratio, with a 1280px maximum long side and a budget
of at most 1024 visual tokens. Small images are not forced to that token count.
The processor pads to 40px alignment, packs native 20px patches, and normalizes
RGB with mean/std 0.5. It preserves the native -1 pixel padding sentinel before
normalization and composites transparency onto the native 8px checkerboard.
Use the included processor rather than preprocessing images separately.

## Loading and generation

```python
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

repo = "suryavanshi/RippleInklingVision-65B"
processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo, trust_remote_code=True, torch_dtype=torch.bfloat16,
    device_map="balanced",
    max_memory={i: int(torch.cuda.get_device_properties(i).total_memory * 0.80)
                for i in range(torch.cuda.device_count())},
).eval()
messages = [{"role": "user", "content": [
    {"type": "image", "image": Image.open("example.png")},
    {"type": "text", "text": "What is shown in this image?"},
]}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
).to(model.get_input_embeddings().weight.device)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    output = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
print(processor.batch_decode(
    output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
)[0])
```

BF16 decoder weights alone exceed 120 GiB. One 80GB GPU cannot hold this model;
use sufficient GPU memory across devices. The projector stays FP32 on loading.
Calling `model.bfloat16()` would convert those saved master weights. CUDA
autocast supplies mixed-precision compute. Generation supports caching, one
beam, and one output sequence per prompt. Multi-image and text-only inputs are
supported; batched generation uses left padding.

## Training and data

Projector-only supervised alignment uses 100,000 QAs from 54,047 distinct train
images, plus 1,020 held-out QAs from 1,019 images. The 17 sources cover 12 task
categories. Explicit training shards of DocVQA and InfographicVQA and filtered
FineVision turns supply the data. FineVision visual dependency, image
correspondence, relevance and formatting ratings must each be at least 4.
Question/answer limits are 384/128 tokens. Image-level splitting, exact RGB
deduplication and protected-evaluation exclusions are applied.

| Source | Training QAs |
|---|---:|
| CoSyn_400k_diagram | 6,800 |
| CoSyn_400k_chart | 9,500 |
| DocVQA | 12,000 |
| dvqa | 4,000 |
| textvqa | 8,000 |
| coco_colors | 4,000 |
| chartqa | 2,500 |
| CoSyn_400k_document | 5,000 |
| vqav2 | 12,000 |
| screenqa | 4,000 |
| tallyqa | 8,000 |
| InfographicVQA | 8,000 |
| clevr | 8,400 |
| ai2d_merged | 1,200 |
| ocrvqa | 3,000 |
| textcaps | 3,000 |
| vsr | 600 |

The recipe uses two epochs, nominal global batch 64, AdamW, peak learning rate
5e-4, cosine decay, 3% warmup and gradient clipping at 1. Prompt, image and
padding labels are masked. Loss projects only supervised causal answer
positions into the vocabulary. The frozen decoder propagates input gradients
to the projector; only the frozen ViT executes without autograd.

Training resumes the intact step-700 alignment checkpoint on Lambda. FSDP
shards the frozen language decoder across GPUs; DDP synchronizes the small
projector. The preserved Adam moments and learning-rate schedule are restored.
GPU count, data ordering and RNG differ across providers, so this is not a
bitwise continuation. The total two-epoch schedule is 3,126 optimizer steps.

The original two-epoch, 3,126-step schedule was stopped after **one epoch / 1,563 optimizer steps** at the user's request. The original learning-rate schedule was retained. This release does not claim completion of two epochs.

Held-out answer loss at step **700**: **1.2342143161683434**. Final held-out
answer loss: **1.1537586293115358**. This is a mechanics/development metric and
does not by itself establish visual accuracy.

## Grounding evaluation

The quick diagnostic contains 128 balanced POPE random cases and 96 synthetic
color/count/spatial/OCR cases. It scores restricted next-token choices after
an `Answer:` prefill. Each case uses the correct image, an opposite-answer
wrong image, text only, and a random projector. Scores at a matched 448px cap
and the 1024-token/1280px training budget are reported separately.

| Input cap | Diagnostic | Condition | Correct | Accuracy |
|---|---|---|---:|---:|
| pixel448 | POPE | image | 97/128 | 75.8% |
| pixel448 | POPE | random_projector | 82/128 | 64.1% |
| pixel448 | POPE | text_only | 84/128 | 65.6% |
| pixel448 | POPE | wrong_image | 71/128 | 55.5% |
| pixel448 | SyntheticPerception | image | 25/96 | 26.0% |
| pixel448 | SyntheticPerception | random_projector | 30/96 | 31.2% |
| pixel448 | SyntheticPerception | text_only | 23/96 | 24.0% |
| pixel448 | SyntheticPerception | wrong_image | 23/96 | 24.0% |
| budget1024 | POPE | image | 104/128 | 81.2% |
| budget1024 | POPE | random_projector | 73/128 | 57.0% |
| budget1024 | POPE | text_only | 84/128 | 65.6% |
| budget1024 | POPE | wrong_image | 73/128 | 57.0% |
| budget1024 | SyntheticPerception | image | 25/96 | 26.0% |
| budget1024 | SyntheticPerception | random_projector | 30/96 | 31.2% |
| budget1024 | SyntheticPerception | text_only | 23/96 | 24.0% |
| budget1024 | SyntheticPerception | wrong_image | 24/96 | 25.0% |

These are small diagnostic subsets, not official full benchmark scores or
unrestricted generation/reasoning scores. Candidate probability mass, paired
statistics, runtime and data provenance are in the included evaluation JSONs.
Near-duplicate images and foundation-model pretraining overlap are unknown.
Results do not establish broad document, OCR or natural-image generalization.

## DocVQA: generated answers

The diagnostic uses 100 distinct official-validation images, with exact RGB
overlap excluded against the training mixture and internal holdout. Prompts
ask for a brief answer; no OCR text or reference answers are provided to the
model. Scores use ANLS on a 0–100 scale and exact match over accepted answers.

| Response cap / scoring | Condition | ANLS | Exact matches | Cap hits |
|---|---|---:|---:|---:|
| 64 tokens / raw response | image | 14.60 | 8/100 | 1 |
| 64 tokens / raw response | wrong_image | 11.57 | 7/100 | 0 |
| 64 tokens / raw response | text_only | 0.00 | 0/100 | 99 |

The 64-token diagnostic scores the raw response. In the 8K run, the primary
score extracts the answer after completed `<think>` reasoning and final-answer
prefixes without consulting references; raw-response scores are retained in
the report. Unfinished reasoning and capped responses remain in the denominator.
The earlier text-only baseline hit the 64-token cap in 99/100 cases and is not
a clean final-answer baseline. Comparisons should use the completed 8K report
and its cap/missing-answer counts. These small diagnostics are not official
full DocVQA benchmark scores.

## Reproducibility and licensing

- Ripple checkpoint: `b172323ffd63e62de9ce1ba3830dfffe493c7671`.
- Inkling backbone: `1df2d97d45210d94f781f42a6521392e5a539e46`.
- FineVision: `3c380a731a3429c1d04693d6ec16d7e683def84c`.
- DocVQA/InfographicVQA source: `539088ef8a8ada01ac8e2e6d4e372586748a265e`.
- Backbone implementation: attributed NVIDIA NeMo AutoModel excerpt,
  `451b5900477226a21c4a7461b29874a64b4fc293`.
- Source repository: https://github.com/suryavanshi/RippleInklingVision.

The base models and retained backbone implementation use Apache-2.0; upstream
notices and license files are included. FineVision constituent datasets retain
their individual licenses and restrictions. No training images are distributed
in this model repository. Training reports and `EXPORT_COMPLETE.json` record
the processor settings, source hashes, sharding configuration and saved
projector checksum. The text-only probe and frozen-parameter sentinels must
remain unchanged for this release to pass its publication checks.

## Ongoing evaluation status

The full model passed CPU loading, processor and cached-image generation checks. The remaining 8K text-only controls and GPU-specific loading verification are still in progress; reports will be updated when complete.
