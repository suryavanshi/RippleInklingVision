"""Back up Lambda run state using Modal storage APIs only, without compute jobs."""
import json
from pathlib import Path


def main():
    import modal
    root = Path('/work/runs/sft-inkling2-lambda-100k-1024-v1')
    if not root.exists():
        # A failed setup/migration has not changed the preserved original run.
        print(json.dumps({'backup': 'no_new_training_state'})); return
    volume = modal.Volume.from_name('ripple-vision-workspace', version=2)
    with volume.batch_upload(force=True) as batch:
        batch.put_directory(root, '/lambda-runs/' + root.name)
        for path in [Path('/work/hf-publication.json'), Path('/work/lambda-migration.json')]:
            if path.exists(): batch.put_file(path, '/lambda-runs/' + path.name)
        log = Path.home() / 'ripple-lambda.log'
        if log.exists(): batch.put_file(log, '/lambda-runs/pipeline.log')
        evaluations = Path('/work/evaluations')
        if evaluations.exists():
            for path in evaluations.glob('rippleinkling-*'):
                batch.put_directory(path, '/lambda-evaluations/' + path.name)
    print(json.dumps({'backup': 'completed', 'run': root.name}), flush=True)


if __name__ == '__main__': main()
