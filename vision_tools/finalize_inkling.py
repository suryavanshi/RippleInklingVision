"""Archive completed Inkling training and export a self-contained HF model."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

from safetensors.torch import load_file
import torch

from .export_hf import export,sha256
from .inkling import ROOT as TOWER,REVISION

RUN=Path('/work/runs/sft-inkling2-diverse-100k-1024-v1')
ARCHIVE=Path('/checkpoints/RippleInkling-65B-archive')
HF_MODEL=Path('/checkpoints/RippleInkling-65B')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--storage-provider',choices=['lambda','modal'],default='lambda')
    parser.add_argument('--early-checkpoint',action='store_true',help='Explicitly archive the requested one-epoch/step-1563 checkpoint')
    args=parser.parse_args()
    run=args.run
    report=json.loads((run/'report.json').read_text())
    assert report['passed'] and report['vision_encoder']=='inkling2' and report['samples']==100000
    assert report['trainable_parameters']==44838656
    expected_metrics={'epoch':1.,'global_step':1563} if args.early_checkpoint else {'epoch':2.,'global_step':3126}
    assert report['train_metrics']==expected_metrics
    if args.early_checkpoint:assert report['requested_epochs_complete'] and not report['original_schedule_complete']
    assert report['metadata']['vision_revision']==REVISION
    contract=json.loads((run/'batch_contract.json').read_text())
    assert contract['global_batch']==64 and contract['max_steps']==3126
    source=run/'final'
    expected=sha256(source/'projector.safetensors')
    state=load_file(str(source/'projector.safetensors'))
    assert sum(value.numel() for value in state.values())==44838656
    assert all(value.dtype==torch.float32 for value in state.values())
    assert list(state['proj.0.weight'].shape)==[4864,4096]
    assert list(state['proj.2.weight'].shape)==[5120,4864]
    marker=ARCHIVE/'ARCHIVE_COMPLETE.json'
    if marker.exists():
        saved=json.loads(marker.read_text())
        assert next(item['sha256'] for item in saved['files'] if item['path']=='projector.safetensors')==expected
    else:
        ARCHIVE.mkdir(parents=True,exist_ok=True)
        shutil.copytree(source,ARCHIVE,dirs_exist_ok=True)
        shutil.copytree(TOWER,ARCHIVE/'vision_tower',dirs_exist_ok=True)
        shutil.copyfile(Path('/opt/ripple/hf_model/APACHE-2.0.txt'),ARCHIVE/'vision_tower/LICENSE')
        for name in ['report.json','metrics.jsonl','gradient_audit.json','run_config.json','trainer_state.json',
                     'batch_contract.json','batch_resume_correction.json']:
            if (run/name).exists():shutil.copyfile(run/name,ARCHIVE/name)
        checkpoints=[path for path in run.glob('checkpoint-*')
                     if all((path/name).exists() for name in ['trainer_state.json','optimizer.pt','scheduler.pt'])]
        resume=None
        if checkpoints:
            latest=max(checkpoints,key=lambda path:int(path.name.split('-')[-1]))
            # Keep its matching projector with its optimizer, even if it predates final.
            shutil.copytree(latest,ARCHIVE/'resume'/latest.name,dirs_exist_ok=True)
            resume=str(ARCHIVE/'resume'/latest.name)
        files=[]
        for path in sorted(ARCHIVE.rglob('*')):
            if path.is_file() and path.name!='ARCHIVE_COMPLETE.json':
                files.append({'path':str(path.relative_to(ARCHIVE)),'bytes':path.stat().st_size,'sha256':sha256(path)})
        archive={'created_at':datetime.now(timezone.utc).isoformat(),'path':str(ARCHIVE),
            'storage_provider':args.storage_provider,'base_revision':report['metadata']['base_revision'],
            'vision_revision':REVISION,'vision_encoder_type':'inkling2','samples':100000,
            'training_steps':json.loads((run/'trainer_state.json').read_text())['global_step'],
            'resume_checkpoint':resume,'files':files}
        marker.write_text(json.dumps(archive,indent=2))
    assert sha256(ARCHIVE/'projector.safetensors')==expected
    exported=export(args.model,ARCHIVE,HF_MODEL)
    assert exported['projector_sha256']==expected and exported['vision_encoder_type']=='inkling2'
    assert exported['default_image_tokens']==1024 and exported['max_long_side']==1280
    result={'status':'completed','archive':str(ARCHIVE),'hf_model':str(HF_MODEL),
        'projector_sha256':expected,'vision_encoder':'inkling2','projector_parameters':44838656,
        'training_report':str(run/'report.json'),'export':exported}
    Path('/work/inkling100k-finalization.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
