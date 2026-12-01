# RippleInklingVision-65B

Training and Hugging Face implementation for frozen Ripple-65B-Preview + the
frozen Inkling-2 ViT, connected by a **44,838,656-parameter** trained projector.

- Hugging Face model: [suryavanshi/RippleInklingVision-65B](https://huggingface.co/suryavanshi/RippleInklingVision-65B)
  (published very early one-epoch checkpoint; work in progress).

![Architecture](hf_model/architecture.svg)

## Current status

The requested **one epoch completed at step 1,563**. The original two-epoch
schedule was stopped early at the user's request; Adam moments and the original
LR schedule were retained. The saved checkpoint remains resumable.

All **1,020 validation QAs** and both **224-image grounding evaluations**
(1280px and 448px, four conditions each) completed. Checkpoints and reports are
backed up. The original training instance was terminated.

The full one-epoch model is **published on Hugging Face** as
[suryavanshi/RippleInklingVision-65B](https://huggingface.co/suryavanshi/RippleInklingVision-65B).
It is a **very early checkpoint and work in progress**, with poor document/OCR
and synthetic-perception performance. The complete Hub revision passed CPU
model, processor, image-processor and cached-image generation checks with
`trust_remote_code=True`; all 17 weight-shard hashes were verified. See the
[Hub loading verification](reports/hf-epoch1-hub-cpu-verification.json).
The remaining 8K text-only controls and GPU-specific package verification are
finishing on the evaluation instance; it will back up results and shut down.

The new path shards the frozen decoder using native PyTorch FSDP and synchronizes
only the projector with DDP. Per-layer identity edges for Ripple's shared value
seed preserve its gradients while allowing frozen blocks to reshard promptly. It restores the projector, Adam moments, scheduler
and global step. GPU count, data ordering and RNG can change across providers.
The implementation passed its multi-GPU parity gate and real full-budget
forward/backward profile before resuming training. The eight-A100 profile
used 24.7 GiB peak memory per measured GPU and confirmed projector gradients
with both pretrained towers frozen.

## Architecture and processor

| Component | Parameters / configuration | Training |
|---|---|---|
| Ripple-65B-Preview decoder | Nominal 65B, width 5120 | Frozen BF16; FSDP sharding |
| Inkling-2 ViT | 292,041,728; 23 layers, width 1024, 16 heads | Frozen BF16 |
| Alignment projector | 44,838,656; LayerNorm → 2×2 concatenate → 4096→4864→5120 with GELU | FP32 master weights; DDP |
| Image processor | Native 20px patches, 40px alignment, ≤1024 tokens / ≤1280px | Aspect-preserving; no forced upsampling |

The processor implements native padding and checkerboard alpha compositing,
then RGB mean/std 0.5 normalization. CLS is removed after vision attention.
Visual embeddings compensate Ripple's embedding scale. Ripple's original
tokenizer, chat template, answer masking and end-of-turn token are retained.
Only answer positions are projected into the vocabulary during training loss.

The included HF source supports `AutoModelForCausalLM`,
`AutoModelForImageTextToText`, `AutoProcessor` and `AutoImageProcessor` with
`trust_remote_code=True`. [Usage and model-card template](hf_model/MODEL_CARD.md).
An exported model is self-contained, with all weights and remote Python code.

## Training data

The audited recipe contains **100,000 QAs / 54,047 unique train images** from
17 sources in 12 task categories, and **1,020 validation QAs / 1,019 images**.
It includes explicit DocVQA and InfographicVQA training shards, plus FineVision
VQAv2, TextVQA, TallyQA, CLEVR, COCO colors, VSR, ChartQA, DVQA, AI2D, CoSyn
charts/documents/diagrams, ScreenQA, TextCaps and OCR-VQA.

FineVision turn ratings for visual dependency, image correspondence, relevance
and formatting must all be ≥4. Image-level splitting, exact RGB deduplication
and protected-evaluation overlap exclusions are applied. The maximum question
and answer lengths are 384 and 128 tokens. See the
[data manifest](reports/diverse100k-data-manifest.json) and [pinned recipe](vision_tools/diverse_recipe.py).
100K denotes QAs rather than unique images. Near-duplicates and foundation-model
pretraining overlap are unknown. Constituent dataset licenses still apply.

The original schedule uses two epochs, nominal global batch 64, AdamW with
peak LR 5e-4, cosine decay, 3% warmup, gradient clipping at 1 and checkpointed
decoder blocks. It was stopped after **one epoch / 1,563 steps**, preserving
the original 3,126-step LR schedule. Only the projector updates.

## Evaluation

<!-- EVAL_RESULTS_START -->
**One epoch completed: step 1,563.**

Full held-out validation loss (1,020 QAs) decreased from **1.2342** at step 700
 to **1.1538** at epoch 1. Frozen-parameter sentinels were unchanged and the
 text-only probe logits matched exactly. See the [training report](reports/lambda-latest-report.json).

Each evaluation scores **224 images / 896 condition scores**: 128 POPE cases
and 96 synthetic perception cases. The same saved FP32 projector is used at
both image budgets. These are restricted-choice diagnostics, not official
full-benchmark or free-generation scores.

| Long-side cap | Diagnostic | Correct image | Wrong image | Text only | Random projector |
|---|---|---:|---:|---:|---:|
| 1280px | POPE | 104/128 (81.2%) | 73/128 (57.0%) | 84/128 (65.6%) | 73/128 (57.0%) |
| 1280px | SyntheticPerception | 25/96 (26.0%) | 24/96 (25.0%) | 23/96 (24.0%) | 30/96 (31.2%) |
| 448px | POPE | 97/128 (75.8%) | 71/128 (55.5%) | 84/128 (65.6%) | 82/128 (64.1%) |
| 448px | SyntheticPerception | 25/96 (26.0%) | 23/96 (24.0%) | 23/96 (24.0%) | 30/96 (31.2%) |

At 1280px, POPE improves by **24.2 percentage points over wrong images**
(paired bootstrap 95% interval: +14.1 to +34.4 points) and by **15.6 points
over text only**. This supports object-presence grounding on this small subset.
Synthetic perception remains near its **25% chance baseline**, with no clear
grounding benefit. Increasing resolution improved POPE here, while synthetic
accuracy remained 26.0%.

The 1280px evaluation took **244.1 seconds** and the 448px evaluation **220.6
seconds**, including model loading and scoring; VM provisioning and transfers
are excluded. Reports include paired controls, probability mass and provenance:
[1280px report](reports/epoch1-pixel1280-report.json),
[448px report](reports/epoch1-pixel448-report.json).

Earlier checkpoints used a fixed 100-image development subset. Their scores
have different denominators from the final 224-image diagnostic and should
not be compared as identical evaluation pools. See the
[step-700 baseline](reports/lambda-latest-grounding-step-700-report.json),
[step-900 diagnostic](reports/lambda-latest-grounding-step-900-report.json)
and [epoch-1 development diagnostic](reports/epoch1-grounding-step-1563-report.json).

**Verification:** multi-GPU parity, optimizer/scheduler restoration,
checkpoint assembly and upload-hold checks passed. All 420 ViT backbone tensors
loaded strictly. Both final evaluations verified that weights were unchanged
and the saved projector matched exactly.
<!-- EVAL_RESULTS_END -->

## DocVQA short-answer evaluation

**8,192-token rerun underway** on the same 100 questions and one-epoch checkpoint.
It keeps the image budget, prompts and greedy decoding fixed. The primary score
uses the answer after completed reasoning and final-answer prefixes, without
reference-dependent extraction. Raw-output scores are retained. Unfinished
reasoning and truncated responses remain in the denominator.

**Earlier 64-token diagnostic on the one-epoch checkpoint (step 1,563).**

| Condition | ANLS (0–100) | Exact matches | 64-token limit hits |
|---|---:|---:|---:|
| Correct image | 14.60 | 8/100 | 1 |
| Wrong image | 11.57 | 7/100 | 0 |
| Text only | 0.00 | 0/100 | 99 |

Under the 64-token protocol, correct images add **3.02 ANLS points** over
wrong documents (paired bootstrap 95% interval: +0.07 to +6.63 points), but
only **one additional exact answer**. Seven of the eight exact answers are
also correct with the wrong document. The text-only model spent its budget
on reasoning: **99/100 outputs reached the cap**. Its zero score is therefore
a capped-generation result, not a clean final-answer baseline; comparisons
against that control should not be interpreted as reading gains. No answers
were dropped or rescored using reference-dependent postprocessing.

The full three-condition run took **9.7 minutes**, including
model loading but excluding provisioning and artifact transfer. There is no
exact RGB image overlap with the training mixture or internal holdout.
Weights were unchanged. Results are backed up and the evaluation VM is
confirmed terminated. See the [raw report](reports/docvqa100-epoch1-report.json),
[predictions](reports/docvqa100-epoch1-predictions.jsonl), and
[selected questions](reports/docvqa100-epoch1-subset.jsonl).


`lambda/docvqa.sh` evaluates **100 questions on distinct official-validation
images** using the one-epoch checkpoint. A fixed seed selects the subset after
excluding exact RGB matches to the 100K training mixture and internal holdout.
It generates up to 64 tokens with greedy cached decoding, retains truncated
answers in the denominator, and reports ANLS and normalized exact match for
correct-image, wrong-image and text-only conditions. No external OCR or
reference answers are supplied in model inputs. Dataset images and weights
remain on Lambda; only text reports are copied locally.

To deploy this inference-only task on an allocated fresh instance:

```bash
python3 lambda_deploy.py setup --instance-id INSTANCE_ID --task docvqa100
```

The pipeline restores the exact step-1,563 FP32 projector from cloud storage,
backs up the predictions and scores, and requests instance termination. HF
publication remains on hold. Small-subset results are diagnostic rather than
full DocVQA benchmark scores.

## Lambda Cloud

The old 40GB-A100 kernel benchmark setup does not fit a replicated BF16 65B model.
Use the sharded multi-GPU path here (2/4/8 GPUs with a memory/profile gate). Lambda availability listings can race with
actual launch requests; a successful instance ID is required before deployment.

```bash
python3 lambda_cloud.py inventory
python3 lambda_cloud.py launch --instance-type gpu_4x_h100_sxm5 --region us-south-3
python3 lambda_cloud.py status
# Wait until the instance is active, then:
python3 lambda_deploy.py setup
python3 lambda_deploy.py logs
```

The API key, read-only `HF_TOKEN` and explicitly authorized publication token
`HF_TOKEN_WRITE` are read from the parent `git_projs/.env`; the existing
SSH key and registered key name `mojo` are reused. Keys are never committed or
printed. Only the required credentials are delivered over SSH to a mode-600
file on the instance. The launch helper caps the instance at $20/hour and
refuses duplicate named instances. The allocated eight-A100 SXM node is $15.92/hour; the last quoted four-H100 rate was $18.76/hour;
check the live API before launching.

The remote pipeline installs pinned Torch 2.8 / CUDA 12.6 (A100/H100) or 12.8 (B200) and Transformers
4.57.1, transfers existing model/data/checkpoint artifacts **directly from
cloud storage to Lambda**, verifies dataset and tower hashes, runs CPU and
multi-GPU parity checks, profiles a full 1024-token image, continues training,
exports the complete model, and evaluates both budgets. Automatic training and
evaluation do not publish a model. The explicitly authorized one-epoch release
uses `HF_TOKEN_WRITE`, the early-checkpoint guards and loading verification in
`lambda/publish_epoch1.sh`.

No pretrained weights or training images are downloaded to the Mac. The storage
migration and backup clients do not launch Modal compute. On exit, the remote
pipeline backs up run state and evaluation reports to cloud storage, then requests
termination of its own Lambda instance. If backup fails, it retains the instance
for recovery; that instance continues billing. For an explicit manual stop:

```bash
python3 lambda_cloud.py terminate
```

Termination destroys Lambda's local disk: verify the cloud backup or successful
HF upload before manually terminating a run whose state you need to preserve.
A failed/ambiguous API launch must be checked with `inventory` before retrying.

## Verification and publication

```bash
python -m unittest vision_tools.test_inkling vision_tools.test_diverse vision_tools.test_sharded -v
# On four CUDA GPUs:
torchrun --standalone --nproc_per_node=4 -m vision_tools.test_fsdp_gpu
```

The multi-GPU gate compares real loss and projector gradients against an
unsharded reference and checks frozen-parameter sentinels. The full-model
profile additionally requires finite gradients, no tower gradients and memory
headroom. CUDA FSDP and full 65B memory/throughput remain unverified until an
instance is allocated; CPU checks do not establish those properties.

HF publication is currently on hold, including after training completes.
The publisher additionally refuses incomplete training, missing evaluation reports,
incorrect projector hashes or changed text-only probes. Its HF README includes
the architecture diagram, preprocessing, usage, training recipe, source counts,
measured scores, limitations, licensing and this GitHub link. The model uses
the name **RippleInkling-65B**.

After the HF release, synchronize its measured text reports into this Git
checkout without downloading weights:

```bash
python -m vision_tools.sync_hf_results
```

See [third-party notices](THIRD_PARTY_NOTICES.md) for pinned sources and licenses.
