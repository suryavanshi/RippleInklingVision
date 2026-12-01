#!/usr/bin/env bash
set -euo pipefail
cd /opt/ripple
set -a
source "$HOME/.config/ripple/lambda.env"
set +a
export PATH="/opt/ripple/.venv/bin:$PATH" PYTHONPATH=/opt/ripple
export HF_HOME=/work/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false RIPPLE_MLP_CHUNK=1024
task_run=/work/runs/sft-inkling2-lambda-100k-1024-v1

# The existing worker stays live until a complete checkpoint is available.
# Install the replacement's shutdown trap only after the cutover succeeds.
python -m vision_tools.limit_epoch "$@"
finish() {
  task_exit=$?
  trap - EXIT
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
task_model=$(python -c "import json; print(json.load(open('/work/lambda-migration.json'))['model'])")
task_resume=$(python -c "import json; print(json.load(open('/work/lambda-migration.json'))['checkpoint'])")
task_gpus=$(python -c 'import torch; print(torch.cuda.device_count())')
python -m unittest vision_tools.test_sharded vision_tools.test_quick_eval vision_tools.test_publication vision_tools.test_limit_epoch -v
timeout --signal=TERM --kill-after=90s 4h \
  torchrun --standalone --nproc_per_node="$task_gpus" -m vision_tools.train_inkling_sharded \
  --model "$task_model" --resume "$task_resume" --stop-after-epoch 1
python - <<'PY'
import json
from pathlib import Path
root=Path('/work/runs/sft-inkling2-lambda-100k-1024-v1')
report=json.loads((root/'report.json').read_text())
assert report['passed'] and report['train_metrics']=={'epoch':1.,'global_step':1563}
(root/'one_epoch_pipeline.json').write_text(json.dumps({'status':'evaluating',
    'training_step':1563,'training_epoch':1,'hf_publication':'on_hold'},indent=2))
PY
python -m vision_tools.backup_lambda
for task_side in 1280 448; do
  timeout --signal=TERM --kill-after=90s 1h python -m vision_tools.evaluate_grounding \
    --model "$task_model" --checkpoint "$task_run/checkpoint-1563" --checkpoint-only \
    --model-parallel --sample-count 224 --batch-size 2 --image-token-budget 1024 \
    --max-long-side "$task_side" --run "rippleinkling-epoch1-pixel${task_side}-lambda-v1"
done
python - <<'PY'
import json
from pathlib import Path
root=Path('/work/runs/sft-inkling2-lambda-100k-1024-v1')
reports={}
for side in [1280,448]:
    path=Path(f'/work/evaluations/rippleinkling-epoch1-pixel{side}-lambda-v1/report.json')
    report=json.loads(path.read_text())
    assert report['provenance']['checkpoint']['training_step']==1563
    assert report['provenance']['protocol']['sample_count']==224
    reports[str(side)]={'path':str(path),'metrics':report['metrics']}
(root/'one_epoch_pipeline.json').write_text(json.dumps({'status':'completed',
    'training_step':1563,'training_epoch':1,'hf_publication':'on_hold','evaluations':reports},indent=2))
print('ONE_EPOCH_EVALUATION_COMPLETE',flush=True)
PY
