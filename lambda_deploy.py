"""Deploy this checkout to the authorized Lambda instance without copying weights locally."""
import argparse
import io
import ipaddress
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

from lambda_cloud import credentials, request, public_status

ROOT = Path(__file__).resolve().parent


def idempotent_ssh(ssh,command,content=None):
    if 'ControlMaster=auto' not in ssh:
        ssh=ssh[:-1]+['-o','ControlMaster=auto','-o','ControlPersist=120',
                     '-o','ControlPath=/private/tmp/ripple-lambda-ssh-%C']+ssh[-1:]
    for attempt in range(3):
        result=subprocess.run(ssh+[command],input=content,check=False)
        if result.returncode==0:return
        if result.returncode!=255 or attempt==2:result.check_returncode()
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['setup', 'logs', 'status'])
    parser.add_argument('--instance-id')
    parser.add_argument('--task',choices=['training','quick100','docvqa100','docvqa8k'],default='training')
    parser.add_argument('--ssh-key', default='/Users/kb/.ssh/id_ed25519')
    parser.add_argument('--env-file', default=str(ROOT.parent.parent / '.env'))
    parser.add_argument('--modal-credentials', default=str(ROOT.parent.parent / 'modal.md'))
    args = parser.parse_args()
    identifier = args.instance_id
    if not identifier: identifier = json.loads((ROOT / 'reports/lambda-instance.json').read_text())['instance_ids'][0]
    info = request('instances/' + identifier, env_file=args.env_file)['data']
    if args.action == 'status':
        print(json.dumps(public_status(info), indent=2)); return
    if info['status'] != 'active': raise RuntimeError('Instance is not active yet')
    ipaddress.ip_address(info['ip'])
    ssh = ['ssh', '-i', args.ssh_key, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
           '-o', 'StrictHostKeyChecking=accept-new', '-o', 'UserKnownHostsFile=/private/tmp/ripple-lambda-known-hosts',
           '-o','ControlMaster=auto','-o','ControlPersist=120','-o','ControlPath=/private/tmp/ripple-lambda-ssh-%C',
           'ubuntu@' + info['ip']]
    if args.action == 'logs':
        idempotent_ssh(ssh,'tail -n 40 ~/ripple-lambda.log');return
    values = credentials(args.env_file)
    from vision_tools.auth import load_modal_credentials
    os.environ['RIPPLE_MODAL_CREDENTIALS'] = args.modal_credentials
    load_modal_credentials()
    remote_env = {'HF_TOKEN': values['HF_TOKEN'], 'LAMBDA_API_KEY': values['LAMBDA_API_KEY'],
                  'LAMBDA_INSTANCE_ID': identifier,
                  'RIPPLE_LAMBDA_TASK':args.task,
                  'MODAL_TOKEN_ID': os.environ['MODAL_TOKEN_ID'], 'MODAL_TOKEN_SECRET': os.environ['MODAL_TOKEN_SECRET']}
    content = '\n'.join(key + '=' + shlex.quote(value) for key, value in remote_env.items()) + '\n'
    idempotent_ssh(ssh,'umask 077; mkdir -p ~/.config/ripple; cat > ~/.config/ripple/lambda.env',content.encode())
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w:gz') as bundle:
        for path in ROOT.rglob('*'):
            if not path.is_file() or any(part in {'.git', '.venv', '__pycache__', '.env', '.private'} for part in path.relative_to(ROOT).parts): continue
            if path.suffix in {'.pyc', '.safetensors', '.pt', '.pth', '.bin', '.arrow'}: continue
            bundle.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    idempotent_ssh(ssh,'mkdir -p ~/RippleInklingVision; tar -xzf - -C ~/RippleInklingVision',archive.getvalue())
    command = ('cd ~/RippleInklingVision || exit 1; nohup flock -n /tmp/ripple-inkling.lock '
               'bash lambda/bootstrap.sh > ~/ripple-lambda.log 2>&1 < /dev/null & echo $!')
    subprocess.run(ssh + [command], check=True)
    print(json.dumps({'status': 'setup_started', 'instance_id': identifier, 'ip': info['ip'],
                      'log': '~/ripple-lambda.log', 'task':args.task,'hf_publication':'on_hold'}))


if __name__ == '__main__': main()
