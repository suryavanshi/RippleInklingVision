"""Back up Lambda run state using Modal storage APIs only, without compute jobs."""
import json
from pathlib import Path


def main():
    import modal
    root = Path('/work/runs/sft-inkling2-lambda-100k-1024-v1')
    evaluations = Path('/work/evaluations')
    if not root.exists() and not any(evaluations.glob('rippleinkling-*')):
        # A failed setup/migration has not changed the preserved original run.
        print(json.dumps({'backup': 'no_new_training_state'})); return
    volume = modal.Volume.from_name('ripple-vision-workspace', version=2)
    with volume.batch_upload(force=True) as batch:
        if root.exists():batch.put_directory(root, '/lambda-runs/' + root.name)
        for path in [Path('/work/hf-publication.json'),Path('/work/hf-staging.json'),Path('/work/publication-state.json'),
                     Path('/work/hf-publication-request.json'),Path('/work/local-hf-verification.json'),
                     Path('/work/hub-hf-verification.json'),Path('/work/hub-cpu-verification.json'),Path('/work/lambda-migration.json')]:
            if path.exists(): batch.put_file(path, '/lambda-runs/' + path.name)
        for name,remote in [('ripple-lambda.log','pipeline.log'),('ripple-one-epoch.log','one-epoch-pipeline.log'),
                            ('ripple-publish.log','publication-pipeline.log')]:
            log = Path.home() / name
            if log.exists():
                if root.exists():batch.put_file(log, '/lambda-runs/' + remote)
                else:
                    for evaluation in evaluations.glob('rippleinkling-*'):
                        batch.put_file(log,'/lambda-evaluations/'+evaluation.name+'/'+remote)
        if evaluations.exists():
            for path in evaluations.glob('rippleinkling-*'):
                batch.put_directory(path, '/lambda-evaluations/' + path.name)
        archive=Path('/checkpoints/RippleInkling-65B-archive')
        if (archive/'ARCHIVE_COMPLETE.json').exists():
            batch.put_directory(archive,'/lambda-archives/RippleInkling-65B-archive')
    print(json.dumps({'backup': 'completed', 'run': root.name}), flush=True)


if __name__ == '__main__': main()
