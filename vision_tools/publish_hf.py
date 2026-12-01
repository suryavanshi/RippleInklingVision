"""Publish only a completed, evaluated RippleInkling-65B model using HF_TOKEN."""
import argparse
import json
import os
from pathlib import Path
import shutil

from huggingface_hub import HfApi

from .export_hf import sha256
from .results import evaluation_rows, update_readme


def model_card(report, data, evaluations):
    sources = '\n'.join(f'| {name} | {count:,} |' for name, count in data['train_sources'].items())
    template = (Path(__file__).resolve().parents[1] / 'hf_model/MODEL_CARD.md').read_text()
    return template.replace('{{DATA_SOURCES}}', sources).replace('{{EVALUATION_ROWS}}', evaluation_rows(evaluations)).replace(
        '{{INITIAL_LOSS}}', str(report['initial_eval']['initial_loss'])).replace(
        '{{FINAL_LOSS}}', str(report['final_eval']['final_loss']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=Path('/checkpoints/RippleInkling-65B'))
    parser.add_argument('--run', type=Path, default=Path('/work/runs/sft-inkling2-lambda-100k-1024-v1'))
    parser.add_argument('--repo-id', default='suryavanshi/RippleInkling-65B')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not args.dry_run and os.environ.get('RIPPLE_ALLOW_HF_UPLOAD') != '1':
        raise RuntimeError('Hugging Face publication is on hold. Re-enable only after new explicit user authorization.')
    report = json.loads((args.run / 'report.json').read_text())
    exported = json.loads((args.model / 'EXPORT_COMPLETE.json').read_text())
    assert report['passed'] and report['train_metrics']['epoch'] == 2.
    assert report['train_metrics']['global_step'] == 3126 and report['samples'] == 100000
    assert report['vision_encoder'] == 'inkling2' and exported['self_contained']
    assert exported['vision_encoder_type'] == 'inkling2' and exported['default_image_tokens'] == 1024
    assert report['frozen_parameter_sentinels_unchanged'] and report['text_probe_max_abs_difference'] == 0.
    for shard in exported['shards']:
        assert (args.model / shard['name']).stat().st_size == shard['bytes']
    evaluations = {}
    for budget in ['pixel448', 'budget1024']:
        path = Path('/work/evaluations') / ('rippleinkling-' + budget) / 'report.json'
        evaluation = json.loads(path.read_text())
        assert evaluation['samples'] == 224 and evaluation['scored_conditions'] == 896
        assert evaluation['projector_tensors_exact'] and evaluation['weights_unchanged']
        assert evaluation['projector_sha256'] == exported['projector_sha256']
        assert evaluation['provenance']['model_export_sha256'] == sha256(args.model / 'EXPORT_COMPLETE.json')
        evaluations[budget] = evaluation
        shutil.copyfile(path, args.model / (budget + '-evaluation.json'))
    data = json.loads(Path('/work/data/diverse-100k-v1/manifest.json').read_text())
    (args.model / 'README.md').write_text(model_card(report, data, evaluations))
    shutil.copyfile(args.run / 'report.json', args.model / 'training-report.json')
    shutil.copyfile(Path(__file__).resolve().parents[1] / 'hf_model/architecture.svg', args.model / 'architecture.svg')
    # Export directories have no training optimizer or private token files.
    for path in args.model.rglob('*'):
        if path.is_file() and (path.name.startswith('.') or path.suffix not in {
                '.py', '.json', '.safetensors', '.md', '.txt', '.svg', '.jinja'}
                and path.name not in {'LICENSE', 'INKLING_LICENSE', 'RIPPLE_LICENSE'}):
            raise RuntimeError(f'Unexpected file in public model export: {path.name}')
    if args.dry_run:
        print(json.dumps({'ready': True, 'repo_id': args.repo_id})); return
    token = os.environ['HF_TOKEN']
    api = HfApi(token=token)
    identity = api.whoami()['name']
    assert args.repo_id == identity + '/RippleInkling-65B', 'Unexpected publishing account/model name'
    api.create_repo(args.repo_id, repo_type='model', private=False, exist_ok=True)
    result = api.upload_folder(repo_id=args.repo_id, folder_path=args.model,
        commit_message='Publish trained RippleInkling-65B with processor, architecture and evaluation reports')
    record = {'status': 'published', 'repo_id': args.repo_id, 'url': 'https://huggingface.co/' + args.repo_id,
              'commit_url': str(result.commit_url), 'projector_sha256': exported['projector_sha256']}
    Path('/work/hf-publication.json').write_text(json.dumps(record, indent=2) + '\n')
    update_readme(Path(__file__).resolve().parents[1], report, evaluations)
    print(json.dumps(record), flush=True)


if __name__ == '__main__': main()
