"""Fetch only published text reports and update the Git checkout's evaluation section."""
import json
from pathlib import Path
from huggingface_hub import hf_hub_download, HfApi
from .results import update_readme


def main():
    root = Path(__file__).resolve().parents[1]
    repo = 'suryavanshi/RippleInkling-65B'
    revision = HfApi().model_info(repo).sha
    values = {}
    for name in ['training-report.json', 'pixel448-evaluation.json', 'budget1024-evaluation.json']:
        downloaded = Path(hf_hub_download(repo, name, revision=revision))
        values[name] = json.loads(downloaded.read_text())
    report = values['training-report.json']
    assert report['passed'] and report['train_metrics']['global_step'] == 3126
    evaluations = {budget: values[budget + '-evaluation.json'] for budget in ['pixel448', 'budget1024']}
    for evaluation in evaluations.values():
        assert evaluation['samples'] == 224 and evaluation['scored_conditions'] == 896
        assert evaluation['projector_tensors_exact'] and evaluation['weights_unchanged']
    for name, value in values.items():
        (root / 'reports' / name).write_text(json.dumps(value, indent=2) + '\n')
    update_readme(root, report, evaluations)
    print(json.dumps({'source': repo, 'revision': revision, 'updated': 'README.md'}))


if __name__ == '__main__': main()
