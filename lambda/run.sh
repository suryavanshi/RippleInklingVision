#!/usr/bin/env bash
set -euo pipefail
cd /opt/ripple
set -a
source "$HOME/.config/ripple/lambda.env"
set +a
export PATH="/opt/ripple/.venv/bin:$PATH"
export PYTHONPATH=/opt/ripple
export HF_HOME=/work/hf
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export RIPPLE_MLP_CHUNK=1024
task_run=/work/runs/sft-inkling2-lambda-100k-1024-v1
mkdir -p /work/logs

finish() {
  task_exit=$?
  trap - EXIT
  # Back up only small trainable/resume artifacts to storage, never start Modal
  # compute. If this backup fails, preserve the instance for recovery.
  if python -m vision_tools.backup_lambda; then
    python - <<'PY'
import json,os
from lambda_cloud import request
request('instance-operations/terminate',{'instance_ids':[os.environ['LAMBDA_INSTANCE_ID']]})
print(json.dumps({'self_termination_requested':True}),flush=True)
PY
  else
    echo 'Backup failed; instance retained for recovery and is still billed.' >&2
  fi
  exit "$task_exit"
}
trap finish EXIT

python - <<'PY'
import json,torch
assert torch.cuda.is_available(), 'Pinned CUDA runtime is incompatible with the instance driver'
count=torch.cuda.device_count()
assert count in [2,4,8], 'This launch requires 2, 4 or 8 GPUs'
assert torch.cuda.is_bf16_supported()
assert all(torch.cuda.get_device_properties(i).total_memory/2**30 > 120.7/count+10 for i in range(count))
print(json.dumps({'cuda_preflight':'passed','torch':torch.__version__,'cuda':torch.version.cuda,
                  'gpus':[torch.cuda.get_device_name(i) for i in range(count)]}),flush=True)
PY
python -m vision_tools.migrate_modal
task_model=$(python -c "import json; print(json.load(open('/work/lambda-migration.json'))['model'])")
task_resume=$(python -c "import json; print(json.load(open('/work/lambda-migration.json'))['checkpoint'])")
task_gpus=$(python -c 'import torch; print(torch.cuda.device_count())')

python -m unittest vision_tools.test_inkling vision_tools.test_diverse vision_tools.test_sharded vision_tools.test_publication vision_tools.test_quick_eval -v
torchrun --standalone --nproc_per_node="$task_gpus" -m vision_tools.test_fsdp_gpu
torchrun --standalone --nproc_per_node="$task_gpus" -m vision_tools.train_inkling_sharded \
  --model "$task_model" --resume "$task_resume" --profile-only
timeout --signal=TERM --kill-after=90s 24h \
  torchrun --standalone --nproc_per_node="$task_gpus" -m vision_tools.train_inkling_sharded \
  --model "$task_model" --resume "$task_resume"
python -m vision_tools.finalize_inkling --model "$task_model" --run "$task_run" --storage-provider lambda
python -m vision_tools.evaluate_grounding --model /checkpoints/RippleInkling-65B \
  --checkpoint /checkpoints/RippleInkling-65B-archive --run rippleinkling-pixel448 \
  --image-token-budget 1024 --max-long-side 448 --model-parallel --batch-size 2
python -m vision_tools.evaluate_grounding --model /checkpoints/RippleInkling-65B \
  --checkpoint /checkpoints/RippleInkling-65B-archive --run rippleinkling-budget1024 \
  --image-token-budget 1024 --max-long-side 1280 --model-parallel --batch-size 2
echo 'Training, export and evaluation completed. Hugging Face publication is on hold at user request.'
