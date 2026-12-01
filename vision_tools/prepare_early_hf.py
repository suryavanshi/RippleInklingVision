"""Reconstruct the authorized one-epoch release entirely on the cloud host."""
import json
from pathlib import Path
import shutil
import sys

from .finalize_inkling import main as finalize

RUN=Path('/work/publication-inputs/epoch1')


def main():
    import modal
    work=modal.Volume.from_name('ripple-vision-workspace',version=2)
    source='/lambda-runs/sft-inkling2-lambda-100k-1024-v1'
    RUN.mkdir(parents=True,exist_ok=True)
    for name in ['report.json','trainer_state.json','batch_contract.json','run_config.json',
                 'gradient_audit.json','initial_validation.json']:
        (RUN/name).write_bytes(b''.join(work.read_file(source+'/'+name)))
    checkpoint=Path('/work/lambda-runs/sft-inkling2-lambda-100k-1024-v1/checkpoint-1563')
    assert json.loads((checkpoint/'trainer_state.json').read_text())['epoch']==1.
    shutil.copytree(checkpoint,RUN/'final',dirs_exist_ok=True)
    for name in ['rippleinkling-epoch1-pixel448-lambda-v1','rippleinkling-epoch1-pixel1280-lambda-v1',
                 'rippleinkling-docvqa100-epoch1-v1']:
        output=Path('/work/evaluations')/name
        output.mkdir(parents=True,exist_ok=True)
        (output/'report.json').write_bytes(b''.join(work.read_file('/lambda-evaluations/'+name+'/report.json')))
    model=json.loads(Path('/work/lambda-migration.json').read_text())['model']
    Path('/work/publication-state.json').write_text(json.dumps({'status':'exporting',
        'repo_id':'suryavanshi/RippleInklingVision-65B','epoch':1,'step':1563},indent=2))
    sys.argv=['finalize_inkling','--model',model,'--run',str(RUN),'--early-checkpoint']
    finalize()
    Path('/work/publication-state.json').write_text(json.dumps({'status':'export_ready',
        'repo_id':'suryavanshi/RippleInklingVision-65B','epoch':1,'step':1563},indent=2))


if __name__=='__main__':main()
