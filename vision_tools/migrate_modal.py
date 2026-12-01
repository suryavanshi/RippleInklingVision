"""Pull preserved artifacts directly onto a Linux training host, without Modal jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

BASE = '/ricursiveAI/Ripple-65B-Preview/b172323ffd63e62de9ce1ba3830dfffe493c7671'
RUN = '/runs/sft-inkling2-diverse-100k-1024-v1'


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(8 * 1024 * 1024): result.update(block)
    return result.hexdigest()


def latest_checkpoint(volume):
    candidates = []
    for entry in volume.listdir(RUN):
        name = Path(entry.path).name
        if not name.startswith('checkpoint-'): continue
        directory = '/' + entry.path.lstrip('/')
        files = {Path(item.path).name for item in volume.listdir(directory)}
        if not {'trainer_state.json', 'projector.safetensors', 'optimizer.pt', 'scheduler.pt',
                'vision_config.json'} <= files: continue
        state = json.loads(b''.join(volume.read_file(directory + '/trainer_state.json')))
        if state.get('max_steps') == 3126:
            candidates.append((state['global_step'], directory))
    if not candidates: raise RuntimeError('No complete batch-64 checkpoint was preserved')
    return max(candidates)[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--evaluation-only',action='store_true')
    parser.add_argument('--docvqa-only',action='store_true')
    args = parser.parse_args()
    if args.docvqa_only:args.evaluation_only=True
    if os.uname().sysname != 'Linux':
        raise RuntimeError('Run on the Lambda Linux host; pretrained weights must not be copied to the Mac')
    import modal
    work = modal.Volume.from_name('ripple-vision-workspace', version=2)
    weights = modal.Volume.from_name('shared-model-weights', version=2)
    checkpoint = ('/lambda-runs/sft-inkling2-lambda-100k-1024-v1/checkpoint-1563'
                  if args.docvqa_only else RUN+'/checkpoint-700' if args.evaluation_only else latest_checkpoint(work))
    plan = []
    def include(volume, source, root):
        for item in volume.listdir(source, recursive=True):
            if int(item.type) != 1: continue
            path = '/' + item.path.lstrip('/')
            if args.evaluation_only and source==checkpoint:
                relative=Path(path).relative_to(source)
                if len(relative.parts)!=1 or relative.suffix not in {'.json','.safetensors','.jinja','.txt','.model'}:continue
            plan.append((volume, path, Path(root) / path.lstrip('/'), item.size))
    include(weights, BASE, '/models')
    sources=['/encoders/inkling2-tower',checkpoint]
    if not args.docvqa_only:sources.insert(1,'/eval-data/fast-grounding-v1')
    if not args.evaluation_only:sources.insert(0,'/data/diverse-100k-v1')
    for source in sources:
        include(work, source, '/work')
    if args.docvqa_only:
        # Copy only QA metadata for the overlap audit, never the 13GB training image store.
        for item in work.listdir('/data/diverse-100k-v1'):
            if Path(item.path).name not in {'train.jsonl','validation.jsonl','manifest.json'}:continue
            source='/'+item.path.lstrip('/')
            plan.append((work,source,Path('/work')/source.lstrip('/'),item.size))
    def copy(item):
        volume, source, target, size = item
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size == size:
            return {'path': str(target), 'bytes': size, 'existing': True}
        temporary = target.with_name(target.name + '.partial')
        with temporary.open('wb') as handle:
            copied = volume.read_file_into_fileobj(source, handle)
        if copied != size or temporary.stat().st_size != size:
            raise RuntimeError('Incomplete transfer: ' + source)
        temporary.replace(target)
        print(json.dumps({'transferred': source, 'bytes': size}), flush=True)
        return {'path': str(target), 'bytes': size, 'existing': False}
    with ThreadPoolExecutor(max_workers=args.workers) as pool: files = list(pool.map(copy, plan))
    if not args.evaluation_only:
        data = Path('/work/data/diverse-100k-v1')
        manifest = json.loads((data / 'manifest.json').read_text())
        assert manifest['samples'] == 100000
        for name, expected in manifest['sha256'].items():assert digest(data / name) == expected,name
    tower = Path('/work/encoders/inkling2-tower')
    marker = json.loads((tower / 'complete.json').read_text())
    assert marker['passed'] and digest(tower / 'vision.safetensors') == marker['vision_sha256']
    state = json.loads((Path('/work') / checkpoint.lstrip('/') / 'trainer_state.json').read_text())
    if args.docvqa_only:
        assert state['global_step']==1563 and state['epoch']==1.
        assert digest(Path('/work')/checkpoint.lstrip('/')/'projector.safetensors') == '3886f0a8530c6a51733b51f748bd8c5ec6179c65958057f1a2a74916587c9a99'
        data=Path('/work/data/diverse-100k-v1')
        manifest=json.loads((data/'manifest.json').read_text())
        for name in ['train.jsonl','validation.jsonl']:assert digest(data/name)==manifest['sha256'][name]
    result = {'status': 'complete', 'checkpoint': '/work' + checkpoint, 'global_step': state['global_step'],
              'model': '/models' + BASE, 'files': files, 'verified_at': datetime.now(timezone.utc).isoformat()}
    Path('/work/lambda-migration.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'files'}), flush=True)


if __name__ == '__main__': main()
