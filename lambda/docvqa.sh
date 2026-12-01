#!/usr/bin/env bash
set -euo pipefail
cd /opt/ripple
set -a
source "$HOME/.config/ripple/lambda.env"
set +a
export PATH="/opt/ripple/.venv/bin:$PATH" PYTHONPATH=/opt/ripple
export HF_HOME=/work/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false RIPPLE_MLP_CHUNK=1024
finish() {
  task_exit=$?
  trap - EXIT
  if python -m vision_tools.backup_lambda; then
    python - <<'PY'
import os,json
from lambda_cloud import request
request('instance-operations/terminate',{'instance_ids':[os.environ['LAMBDA_INSTANCE_ID']]})
print(json.dumps({'self_termination_requested':True}),flush=True)
PY
  else
    echo 'Backup failed; retain instance for result recovery; still billed.' >&2
  fi
  exit "$task_exit"
}
trap finish EXIT
python - <<'PY'
import torch,json
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert torch.cuda.device_count() in [2,4,8]
print(json.dumps({'cuda_preflight':'passed','gpus':torch.cuda.device_count()}),flush=True)
PY
python -m unittest vision_tools.test_docvqa vision_tools.test_eval_backup -v
python -m vision_tools.migrate_modal --docvqa-only --workers 8
python -m vision_tools.prepare_docvqa
task_model=$(python -c "import json; print(json.load(open('/work/lambda-migration.json'))['model'])")
task_checkpoint=$(python -c "import json; print(json.load(open('/work/lambda-migration.json'))['checkpoint'])")
task_tokens=64
task_timeout=2h
task_name=rippleinkling-docvqa100-epoch1-v1
if [ "${RIPPLE_LAMBDA_TASK:-docvqa100}" = docvqa8k ]; then
  task_tokens=8192
  task_timeout=8h
  task_name=rippleinkling-docvqa100-epoch1-8k-v1
fi
timeout --signal=TERM --kill-after=90s "$task_timeout" python -m vision_tools.evaluate_docvqa \
  --model "$task_model" --checkpoint "$task_checkpoint" --batch-size 4 \
  --max-new-tokens "$task_tokens" --run "$task_name"
echo 'DOCVQA100_COMPLETE: Hugging Face publication remains on hold.'
