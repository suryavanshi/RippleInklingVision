# RippleInkling-65B

Training and Hugging Face implementation for frozen Ripple-65B-Preview + the
frozen Inkling-2 ViT, connected by a **44,838,656-parameter** trained projector.

- Code: [suryavanshi/RippleInklingVision](https://github.com/suryavanshi/RippleInklingVision)
- Intended model release: [suryavanshi/RippleInkling-65B](https://huggingface.co/suryavanshi/RippleInkling-65B)
  (publication waits for completed training and evaluation).

![Architecture](hf_model/architecture.svg)

## Current status

The 100K-QA dataset and a complete **step-700 / 3,126** training checkpoint
are preserved in cloud storage. The original compute jobs remain stopped.
On November 29, 2026, Lambda advertised four H100 80GB GPUs in `us-south-3`,
but the actual launch returned **insufficient capacity**. No Lambda instance
was allocated. Subsequent availability checks found no H100/H200/B200 capacity.
Training is **not running** on Lambda yet.

The new path shards the frozen decoder using native PyTorch FSDP and synchronizes
only the projector with DDP. It restores the projector, Adam moments, scheduler
and global step. GPU count, data ordering and RNG can change across providers.
The implementation must pass a multi-GPU parity gate and a real full-budget
forward/backward profile before continuing the remaining training.

## Architecture and processor

| Component | Parameters / configuration | Training |
|---|---|---|
| Ripple-65B-Preview decoder | Nominal 65B, width 5120 | Frozen BF16; FSDP across four H100s |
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

Training uses two epochs, nominal global batch 64, AdamW with peak LR 5e-4,
cosine decay, 3% warmup, gradient clipping at 1 and checkpointed decoder blocks.
The full schedule has **3,126 optimizer steps**. Only the projector updates.

## Evaluation

<!-- EVAL_RESULTS_START -->
**RippleInkling-65B benchmark results are pending.** The incomplete alignment
run has not produced a completed grounding evaluation. No accuracy number is
claimed for the trained model yet.

The pretrained ViT passed strict loading of all **420 BF16 backbone tensors**
and produced finite, distinct red/blue image features (RMS difference 0.06032).
This validates mechanics, not task accuracy. **17/17 CPU checks pass.** The regression suite covers
HF save/load/generation, native processing, projector-only gradients, sharded
export, source filters, and exact Adam/scheduler continuation; see
[test output](reports/inkling-only-cpu-tests.log).

After training, the evaluation runs **224 images × 4 conditions = 896 scored
cases** at each of a matched 448px cap and the 1024-token/1280px training budget.
It uses 128 balanced POPE random cases and 96 synthetic color/count/spatial/OCR
cases, with correct-image, wrong-image, text-only and random-projector controls.
These are restricted-choice diagnostics, not official full benchmark or
unrestricted-generation scores. Publication inserts measured results from the
completed JSON reports into this section and the HF model card.
<!-- EVAL_RESULTS_END -->

## Lambda Cloud

The old 40GB-A100 kernel benchmark setup does not fit a replicated BF16 65B model.
Use the sharded four-H100 path here. Lambda availability listings can race with
actual launch requests; a successful instance ID is required before deployment.

```bash
python3 lambda_cloud.py inventory
python3 lambda_cloud.py launch --instance-type gpu_4x_h100_sxm5 --region us-south-3
python3 lambda_cloud.py status
# Wait until the instance is active, then:
python3 lambda_deploy.py setup
python3 lambda_deploy.py logs
```

The API key and HF token are read from the parent `git_projs/.env`; the existing
SSH key and registered key name `mojo` are reused. Keys are never committed or
printed. Only the required credentials are delivered over SSH to a mode-600
file on the instance. The launch helper caps the instance at $20/hour and
refuses duplicate named instances. The last quoted four-H100 rate was $18.76/hour;
check the live API before launching.

The remote pipeline installs pinned Torch 2.8 / CUDA 12.8 and Transformers
4.57.1, transfers existing model/data/checkpoint artifacts **directly from
cloud storage to Lambda**, verifies dataset and tower hashes, runs CPU and
multi-GPU parity checks, profiles a full 1024-token image, continues training,
exports the complete model, evaluates both budgets, and uploads the result to
`suryavanshi/RippleInkling-65B` using `HF_TOKEN`.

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

The publisher refuses incomplete training, missing evaluation reports,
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
