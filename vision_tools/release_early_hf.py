"""Make only the explicitly requested, Hub-verified staging revision public."""
import json
import os
from pathlib import Path

from huggingface_hub import HfApi

from .publish_early_hf import REPO,PROJECTOR


def release(verification_path):
    if os.environ.get('RIPPLE_ALLOW_HF_UPLOAD')!='1' or os.environ.get('RIPPLE_PUBLISH_AFTER_VERIFY')!='1':
        raise RuntimeError('Explicit public-release gates are not enabled')
    record_path=Path('/work/hf-publication.json')
    record=json.loads(record_path.read_text())
    proof=json.loads(Path(verification_path).read_text())
    assert record['repo_id']==REPO and record['training_step']==1563 and record['early_checkpoint']
    assert proof['passed'] and proof['model']==REPO and proof['revision']==record['revision']
    assert proof['trust_remote_code'] and proof['cached_image_generation']
    assert proof['projector_sha256']==record['projector_sha256']==PROJECTOR
    api=HfApi(token=os.environ['HF_TOKEN_WRITE'])
    assert api.whoami()['name']=='suryavanshi'
    info=api.model_info(REPO)
    assert info.sha==record['revision'],'Repository changed after the verified revision'
    if info.private:api.update_repo_visibility(repo_id=REPO,repo_type='model',private=False)
    info=api.model_info(REPO)
    assert not info.private and info.sha==record['revision']
    record.update(status='published',private=False,hub_load_verified=True)
    record_path.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)
    return record
