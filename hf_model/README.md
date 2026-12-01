# RippleInkling-65B Hugging Face implementation

This directory contains the standalone model, Inkling image processor and
remote-code dependencies. The complete model will be published as
[suryavanshi/RippleInkling-65B](https://huggingface.co/suryavanshi/RippleInkling-65B)
after completed training/evaluation and a new user instruction authorizing upload.
Publication is currently on hold; the Hub model repository has not been created.


The requested one-epoch run completed at step 1,563. Full validation loss was
**1.1538** (1,020 QAs). At the native 1280px cap, the 224-image diagnostic scored
**104/128 POPE (81.3%)** and **25/96 synthetic perception (26.0%)**. Synthetic
perception remains near chance. These are restricted-choice diagnostics;
[full reports and controls](../README.md#evaluation) are in the training repo.
The checkpoint is backed up; these results do not imply a published HF model.


The separate 100-question DocVQA validation diagnostic scored **14.60 ANLS**
and **8/100 exact matches**, versus **11.57 ANLS / 7/100** with wrong documents.
The text-only control mostly exhausted the 64-token budget on reasoning and
is not a clean final-answer baseline. A rerun with an 8,192-token cap and
reference-independent final-answer extraction is in progress.
[DocVQA protocol, controls and reports](../README.md#docvqa-short-answer-evaluation).

Source and training instructions:
[suryavanshi/RippleInklingVision](https://github.com/suryavanshi/RippleInklingVision).

See [the detailed model-card template](MODEL_CARD.md) for architecture,
processor settings, loading/generation, data sources and evaluation protocol.
The publisher fills the result placeholders with completed reports; placeholders
are never uploaded as measured results.

```python
from transformers import AutoModelForCausalLM, AutoProcessor
import torch

repo = "suryavanshi/RippleInkling-65B"
processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo, trust_remote_code=True, torch_dtype=torch.bfloat16,
    device_map="balanced",
)
```

Use enough total GPU memory for BF16 65B weights plus activations. The projector
loads as FP32. Images use native 20px patches and 2×2 merging, with a saved
1024-token/1280px cap. Ripple's tokenizer and chat template are retained.
