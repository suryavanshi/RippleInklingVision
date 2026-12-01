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
python -m vision_tools.migrate_modal --docvqa-only
python -m vision_tools.prepare_docvqa
task_model=$(python -c "import json; print(json.load(open('/work/lambda-migration.json'))['model'])")
task_checkpoint=$(python -c "import json; print(json.load(open('/work/lambda-migration.json'))['checkpoint'])")
timeout --signal=TERM --kill-after=90s 2h python -m vision_tools.evaluate_docvqa \
  --model "$task_model" --checkpoint "$task_checkpoint" --batch-size 4 --max-new-tokens 64
echo 'DOCVQA100_COMPLETE: Hugging Face publication remains on hold.'
