"""Prepare a fixed official-validation DocVQA subset on the cloud host only."""
import hashlib
import io
import json
import os
from pathlib import Path
import random

from huggingface_hub import HfApi,hf_hub_download
from PIL import Image
import pyarrow.parquet as pq

from .diverse_recipe import DOCVQA,REVISIONS
from .reference_protocol import sha256

ROOT=Path('/work/eval-data/docvqa100-epoch1-v1')
SEED=20261201


def main():
    if os.uname().sysname!='Linux':raise RuntimeError('Dataset images must stay on the cloud host')
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'manifest.json').exists():
        manifest=json.loads((ROOT/'manifest.json').read_text())
        assert manifest['samples']==100 and sha256(ROOT/'examples.jsonl')==manifest['examples_sha256']
        print(json.dumps(manifest),flush=True);return
    data=Path('/work/data/diverse-100k-v1')
    manifest=json.loads((data/'manifest.json').read_text())
    excluded=set()
    for name in ['train.jsonl','validation.jsonl']:
        assert sha256(data/name)==manifest['sha256'][name]
        excluded.update(json.loads(line)['image_sha256'] for line in (data/name).read_text().splitlines())
    info=HfApi().dataset_info(DOCVQA,revision=REVISIONS[DOCVQA])
    assert info.sha==REVISIONS[DOCVQA]
    files=sorted(x.rfilename for x in info.siblings
                 if x.rfilename.startswith('DocVQA/validation-') and x.rfilename.endswith('.parquet'))
    assert len(files)==6
    paths={};candidates=[]
    for name in files:
        print(json.dumps({'downloading_validation_shard':name}),flush=True)
        paths[name]=hf_hub_download(DOCVQA,name,repo_type='dataset',revision=info.sha)
        # Read small question metadata first; decode images only after random selection.
        table=pq.read_table(paths[name],columns=['questionId','question','answers','data_split'])
        for index,row in enumerate(table.to_pylist()):
            assert row['data_split'].lower() in ['val','validation']
            candidates.append((name,index,row))
    assert len(candidates)==5349
    random.Random(SEED).shuffle(candidates)
    selected=[];seen=set();overlap=0;image_tables={}
    for name,index,row in candidates:
        if name not in image_tables:image_tables[name]=pq.read_table(paths[name],columns=['image'])
        raw=image_tables[name]['image'][index].as_py()
        payload=raw['bytes'] if isinstance(raw,dict) else raw
        if not payload:raise ValueError('Missing embedded validation image')
        with Image.open(io.BytesIO(payload)) as opened:image=opened.convert('RGB')
        digest=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
        if digest in excluded:
            overlap+=1;continue
        if digest in seen:continue
        if not row['answers'] or not all(isinstance(a,str) and a.strip() for a in row['answers']):
            raise ValueError('Missing validation references')
        seen.add(digest)
        picture=ROOT/f'image-{len(selected):03d}.png'
        image.save(picture)
        selected.append({'index':len(selected),'question_id':row['questionId'],'question':row['question'],
            'answers':row['answers'],'image':str(picture),'image_sha256':digest,
            'image_width':image.width,'image_height':image.height,'source_file':name,'source_row':index})
        if len(selected)==100:break
    assert len(selected)==100 and not seen & excluded
    (ROOT/'examples.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in selected))
    result={'dataset':DOCVQA,'config':'DocVQA','split':'validation','revision':info.sha,
        'samples':100,'unique_images':100,'validation_population':5349,'seed':SEED,
        'selection':'Shuffle all validation QAs; accept first 100 distinct non-overlapping RGB images; no answer-length filter',
        'overlap_rejections':overlap,'overlap_with_current_training_and_holdout':0,
        'excluded_image_hashes':len(excluded),'training_metadata_sha256':manifest['sha256']['train.jsonl'],
        'examples_sha256':sha256(ROOT/'examples.jsonl'),
        'limitations':['Exact RGB exclusion; near-duplicates and base-model pretraining overlap are unknown.',
                      'One question per unique image; small diagnostic subset, not the full benchmark.']}
    (ROOT/'manifest.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
