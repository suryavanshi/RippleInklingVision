#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
task_root="$PWD"
set -a
source "$HOME/.config/ripple/lambda.env"
set +a
bootstrap_failure() {
  task_code=$?
  trap - EXIT
  if [ "$task_code" -ne 0 ]; then
    if [ -d /work/runs/sft-inkling2-lambda-100k-1024-v1 ]; then
      echo 'Existing run state detected; retain instance for recovery.' >&2
      exit "$task_code"
    fi
    # Setup has not changed the original cloud checkpoint. Do not leave an
    # unused paid instance behind if installing dependencies fails.
    python3 - <<'PY'
import os
from lambda_cloud import request
request('instance-operations/terminate', {'instance_ids': [os.environ['LAMBDA_INSTANCE_ID']]})
print('Terminated instance after bootstrap failure', flush=True)
PY
  fi
  exit "$task_code"
}
trap bootstrap_failure EXIT
sudo install -d -o "$(id -un)" -g "$(id -gn)" /work /models /checkpoints /opt/ripple
# Use a fresh instance; never overlay an unrelated project or disk mount.
if [ -n "$(find /opt/ripple -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  echo '/opt/ripple is already populated; inspect before deployment' >&2; exit 1
fi
sudo rmdir /opt/ripple
sudo ln -s "$task_root" /opt/ripple
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
task_cuda=cu126
task_gpu_name=$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)
if [[ "$task_gpu_name" == *B200* ]]; then task_cuda=cu128; fi
.venv/bin/python -m pip install torch==2.8.0 --index-url "https://download.pytorch.org/whl/$task_cuda"
.venv/bin/python -m pip install -r lambda/requirements.txt
if [ "${RIPPLE_LAMBDA_TASK:-training}" = quick100 ]; then exec bash lambda/evaluate.sh; fi
if [[ "${RIPPLE_LAMBDA_TASK:-training}" == docvqa* ]]; then exec bash lambda/docvqa.sh; fi
exec bash lambda/run.sh
