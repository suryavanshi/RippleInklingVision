# RippleInkling-65B Hugging Face implementation

This directory contains the standalone model, Inkling image processor and
remote-code dependencies. The complete model will be published as
[suryavanshi/RippleInkling-65B](https://huggingface.co/suryavanshi/RippleInkling-65B)
after training and evaluation complete.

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
