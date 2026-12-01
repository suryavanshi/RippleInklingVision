"""Publish the explicitly authorized, audited early checkpoint; never lift upload gates implicitly."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil

from huggingface_hub import HfApi

from .export_hf import sha256
from .publish_hf import model_card

MODEL=Path('/checkpoints/RippleInkling-65B')
RUN=Path('/work/publication-inputs/epoch1')
REPO='suryavanshi/RippleInklingVision-65B'
PROJECTOR='3886f0a8530c6a51733b51f748bd8c5ec6179c65958057f1a2a74916587c9a99'


def prepare_release(model,run,allow_pending_docvqa8k=False):
    report=json.loads((run/'report.json').read_text())
    exported=json.loads((model/'EXPORT_COMPLETE.json').read_text())
    assert report['passed'] and report['train_metrics']=={'epoch':1.,'global_step':1563}
    assert report['requested_epochs_complete'] and not report['original_schedule_complete']
    assert report['samples']==100000 and report['trainable_parameters']==44838656
    assert report['frozen_parameter_sentinels_unchanged'] and report['text_probe_max_abs_difference']==0.
    assert exported['self_contained'] and exported['vision_encoder_type']=='inkling2'
    assert exported['base_revision']==report['metadata']['base_revision']
    assert exported['vision_revision']==report['metadata']['vision_revision']
    assert exported['projector_sha256']==PROJECTOR
    assert exported['default_image_tokens']==1024 and exported['max_long_side']==1280
    for shard in exported['shards']:assert (model/shard['name']).stat().st_size==shard['bytes']
    evaluations={}
    for label,side in [('pixel448',448),('budget1024',1280)]:
        path=Path(f'/work/evaluations/rippleinkling-epoch1-pixel{side}-lambda-v1/report.json')
        evaluation=json.loads(path.read_text())
        assert evaluation['samples']==224 and evaluation['scored_conditions']==896
        assert evaluation['weights_unchanged'] and evaluation['projector_tensors_exact']
        assert evaluation['projector_sha256']==PROJECTOR
        provenance=evaluation['training_checkpoint']
        assert provenance['training_step']==1563 and provenance['training_epoch']==1.
        assert provenance['base_revision']==report['metadata']['base_revision']
        assert provenance['vision_revision']==report['metadata']['vision_revision']
        evaluations[label]=evaluation
        shutil.copyfile(path,model/f'{label}-evaluation.json')
    docs={}
    for label,name in [('64 tokens / raw response','rippleinkling-docvqa100-epoch1-v1'),
                       ('8192 tokens / final answer','rippleinkling-docvqa100-epoch1-8k-v1')]:
        path=Path('/work/evaluations')/name/'report.json'
        if not path.exists() and '8192' in label and allow_pending_docvqa8k:continue
        evaluation=json.loads(path.read_text())
        assert evaluation['samples']==100 and evaluation['scored_conditions']==300
        checkpoint=(evaluation.get('provenance',{}).get('checkpoint') or {})
        assert checkpoint['training_step']==1563 and checkpoint['projector_sha256']==PROJECTOR
        docs[label]=evaluation
        shutil.copyfile(path,model/('docvqa-8k-evaluation.json' if '8192' in label else 'docvqa-64-evaluation.json'))
    data=json.loads(Path('/work/data/diverse-100k-v1/manifest.json').read_text())
    initial=json.loads((run/'initial_validation.json').read_text())
    card=model_card(report,data,evaluations,repo_id=REPO,early_checkpoint=True,
                    docvqa_reports=docs,initial_validation=initial)
    if allow_pending_docvqa8k and len(docs)==1:
        card+='\n## Private staging status\n\nThe 8K-control evaluation and full-model GPU loading verification are still in progress. This private staging revision is not the public release.\n'
    assert '{{' not in card and 'Very early checkpoint' in card and REPO in card
    (model/'README.md').write_text(card)
    root=Path(__file__).resolve().parents[1]
    for src,dst in [(run/'report.json','training-report.json'),
                    (run/'trainer_state.json','training-state.json'),
                    (run/'initial_validation.json','initial-validation.json'),
                    (root/'hf_model/architecture.svg','architecture.svg'),
                    (root/'hf_model/APACHE-2.0.txt','LICENSE'),
                    (root/'THIRD_PARTY_NOTICES.md','THIRD_PARTY_NOTICES.md')]:
        shutil.copyfile(src,model/dst)
    for path in model.rglob('*'):
        if path.is_file():
            assert not path.name.startswith('.')
            assert path.suffix in {'.py','.json','.safetensors','.md','.txt','.svg','.jinja'} or path.name in {
                'LICENSE','INKLING_LICENSE','RIPPLE_LICENSE'}
            assert 'optimizer' not in path.name and path.name!='token'
    return exported


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,default=MODEL)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--stage-private',action='store_true',help='Stage immutable weights privately while the GPU evaluation finishes')
    parser.add_argument('--stage-public',action='store_true',help='Publish an early package after CPU verification while GPU verification/evaluation finish')
    args=parser.parse_args()
    if not args.dry_run and os.environ.get('RIPPLE_ALLOW_HF_UPLOAD')!='1':
        raise RuntimeError('Explicit upload authorization gate is not enabled')
    upload_lock=open('/tmp/ripple-hf-upload.lock','w')
    fcntl.flock(upload_lock,fcntl.LOCK_EX)
    assert not (args.stage_private and args.stage_public)
    exported=prepare_release(args.model,args.run,allow_pending_docvqa8k=args.stage_private or args.stage_public)
    if not args.stage_private:
        verification=json.loads(Path('/work/local-hf-verification.json').read_text())
        assert verification['passed'] and verification['projector_sha256']==PROJECTOR
        shutil.copyfile('/work/local-hf-verification.json',args.model/'load-verification.json')
    if args.stage_public:
        card=args.model/'README.md'
        text=card.read_text().replace('## Private staging status','## Ongoing evaluation status').replace(
            'The 8K-control evaluation and full-model GPU loading verification are still in progress. This private staging revision is not the public release.',
            'The full model passed CPU loading, processor and cached-image generation checks. The remaining 8K text-only controls and GPU-specific loading verification are still in progress; reports will be updated when complete.')
        card.write_text(text)
    if args.dry_run:
        print(json.dumps({'ready':True,'repo_id':REPO,'early_checkpoint':True}));return
    api=HfApi(token=os.environ['HF_TOKEN_WRITE'])
    identity=api.whoami()
    assert identity['name']=='suryavanshi'
    if identity.get('auth',{}).get('accessToken',{}).get('role')=='read':
        raise RuntimeError('Configured HF_TOKEN_WRITE does not have write access')
    if args.stage_private:
        from huggingface_hub.errors import RepositoryNotFoundError
        try:assert api.model_info(REPO).private,'Refusing to stage unverified weights into an existing public repository'
        except RepositoryNotFoundError:pass
    api.create_repo(REPO,repo_type='model',private=args.stage_private,exist_ok=True)
    if not args.stage_private and api.model_info(REPO).private:
        api.update_repo_visibility(repo_id=REPO,repo_type='model',private=False)
    result=api.upload_folder(repo_id=REPO,folder_path=str(args.model),
        commit_message='Publish early one-epoch RippleInklingVision-65B checkpoint (work in progress)')
    private=api.model_info(REPO).private
    record={'status':'staged_private' if args.stage_private else 'published_pending_gpu_verification' if args.stage_public else 'uploaded_private' if private else 'published',
        'private':private,'repo_id':REPO,'url':'https://huggingface.co/'+REPO,
        'revision':result.oid,'commit_url':result.commit_url,'early_checkpoint':True,
        'epoch':1,'training_step':1563,'projector_sha256':exported['projector_sha256']}
    target=Path('/work/hf-staging.json' if args.stage_private or args.stage_public else '/work/hf-publication.json')
    target.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
