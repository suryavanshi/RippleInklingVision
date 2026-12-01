#!/usr/bin/env bash
set -euo pipefail
cd /opt/ripple
set -a
source "$HOME/.config/ripple/lambda.env"
set +a
export PATH="/opt/ripple/.venv/bin:$PATH" PYTHONPATH=/opt/ripple
export HF_HOME=/work/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false RIPPLE_MLP_CHUNK=1024
task_run=rippleinkling-step700-quick100-lambda-v1
mkdir -p "/work/evaluations/$task_run"
python - <<'PY'
import torch,json
assert torch.cuda.is_available() and torch.cuda.device_count()==4
assert torch.cuda.is_bf16_supported()
print(json.dumps({'evaluation_only':True,'gpus':[torch.cuda.get_device_name(i) for i in range(4)]}),flush=True)
PY
python -m vision_tools.migrate_modal --evaluation-only
timeout --signal=TERM --kill-after=60s 30m python -m vision_tools.evaluate_grounding \
  --model /models/ricursiveAI/Ripple-65B-Preview/b172323ffd63e62de9ce1ba3830dfffe493c7671 \
  --checkpoint /work/runs/sft-inkling2-diverse-100k-1024-v1/checkpoint-700 \
  --checkpoint-only --model-parallel --sample-count 100 --image-token-budget 1024 \
  --max-long-side 1280 --batch-size 2 --run "$task_run"
echo 'QUICK100_COMPLETE: fetch /work/evaluations/rippleinkling-step700-quick100-lambda-v1 and terminate instance.'
