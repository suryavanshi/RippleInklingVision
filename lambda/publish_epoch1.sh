#!/usr/bin/env bash
set -euo pipefail
cd /opt/ripple
set -a
source "$HOME/.config/ripple/lambda.env"
set +a
export PATH="/opt/ripple/.venv/bin:$PATH" PYTHONPATH=/opt/ripple HF_HOME=/work/hf
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false RIPPLE_MLP_CHUNK=1024
finish() {
  task_exit=$?
  trap - EXIT
  if [ "$task_exit" -ne 0 ]; then
    echo 'Publication failed; backing up reports and retaining this VM for recovery.' >&2
    python -m vision_tools.backup_lambda || true
    exit "$task_exit"
  fi
  if python -m vision_tools.backup_lambda; then
    python - <<'PY'
import json,os,signal
from pathlib import Path
from lambda_cloud import request
record=json.loads(Path('/work/hf-publication-request.json').read_text())
pid=record['evaluation_wrapper_pid']
path=Path(f'/proc/{pid}/cmdline')
if path.exists():
    command=path.read_bytes().replace(b'\0',b' ').decode()
    if 'bash lambda/docvqa.sh' in command:os.kill(pid,signal.SIGKILL)
request('instance-operations/terminate',{'instance_ids':[os.environ['LAMBDA_INSTANCE_ID']]})
print(json.dumps({'publication_complete_self_termination_requested':True}),flush=True)
PY
  else
    echo 'Backup failed; instance retained for recovery and is still billed.' >&2
  fi
  exit "$task_exit"
}
trap finish EXIT
python -m unittest vision_tools.test_publication -v
python -m vision_tools.prepare_early_hf
python - <<'PY'
import json,time
from pathlib import Path
request=json.loads(Path('/work/hf-publication-request.json').read_text())
assert request['repo_id']=='suryavanshi/RippleInklingVision-65B' and request['user_authorized_upload']
report=Path('/work/evaluations/rippleinkling-docvqa100-epoch1-8k-v1/report.json')
deadline=time.monotonic()+8*3600
Path('/work/publication-state.json').write_text(json.dumps({'status':'waiting_for_evaluation_gpu_release','export_ready':True}))
while not report.exists():
    cmd=Path('/proc/3414/cmdline')
    if not cmd.exists() or not cmd.read_bytes():raise RuntimeError('Evaluation ended without a complete report')
    if time.monotonic()>deadline:raise RuntimeError('Evaluation wait timed out')
    time.sleep(10)
evaluation=json.loads(report.read_text())
assert evaluation['passed'] and evaluation['scored_conditions']==300
while Path('/proc/3414/cmdline').exists() and Path('/proc/3414/cmdline').read_bytes():time.sleep(2)
PY
task_checkpoint=/work/lambda-runs/sft-inkling2-lambda-100k-1024-v1/checkpoint-1563
python -m vision_tools.verify_public_model --model /checkpoints/RippleInkling-65B \
  --checkpoint "$task_checkpoint" --report /work/local-hf-verification.json
# Only this explicitly requested publication enables the upload gate.
set -a
source "$HOME/.config/ripple/lambda.env"
set +a
export RIPPLE_ALLOW_HF_UPLOAD=1
export RIPPLE_PUBLISH_AFTER_VERIFY=1
python -m vision_tools.publish_early_hf --dry-run
python -m vision_tools.publish_early_hf
task_revision=$(python -c "import json; print(json.load(open('/work/hf-publication.json'))['revision'])")
python -m vision_tools.verify_public_model --model suryavanshi/RippleInklingVision-65B \
  --revision "$task_revision" --reuse-export /checkpoints/RippleInkling-65B \
  --checkpoint "$task_checkpoint" --report /work/hub-hf-verification.json
python - <<'PY'
import json
from pathlib import Path
p=Path('/work/hf-publication.json');record=json.loads(p.read_text())
record['hub_load_verified']=json.loads(Path('/work/hub-hf-verification.json').read_text())['passed']
p.write_text(json.dumps(record,indent=2)+'\n')
Path('/work/publication-state.json').write_text(json.dumps({'status':'published_and_verified','repo_id':record['repo_id'],'url':record['url']}))
print(json.dumps(record),flush=True)
PY
