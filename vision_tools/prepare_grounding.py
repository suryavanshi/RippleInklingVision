"""Small balanced POPE subset plus controlled synthetic perception diagnostics."""
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import random

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from .prepare import ImageStoreWriter
from .prepare_eval_suite import digest_image, synthetic_examples

ROOT = Path('/work/eval-data/fast-grounding-v1')
REPO = 'lmms-lab-encoder/POPE'


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / 'manifest.json').exists():
        print((ROOT / 'manifest.json').read_text(), flush=True)
        return
    forbidden = {json.loads(line)['image_sha256'] for line in Path('/work/data/66000/train.jsonl').read_text().splitlines()}
    api = HfApi()
    info = api.dataset_info(REPO, files_metadata=True)
    files = [x.rfilename for x in info.siblings if x.rfilename.endswith('.parquet')]
    print(json.dumps({'repo':REPO,'revision':info.sha,'parquet_files':files}), flush=True)
    # The default split contains all three POPE categories. Select random negatives.
    default_files = [f for f in files if f.startswith('data/') or f.startswith('default/')]
    files = default_files or files
    pools, excluded = defaultdict(list), Counter()
    seen_questions = set()
    payload_cache = {}
    for name in sorted(files):
        path = hf_hub_download(REPO, name, repo_type='dataset', revision=info.sha)
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    if row.get('category') != 'random':
                        continue
                    answer = str(row.get('answer','')).strip().lower()
                    if answer not in ['yes','no']:
                        continue
                    question = row.get('question',row.get('text','')).strip()
                    image_key = row.get('image_source', str(row.get('image_id','')))
                    key = (image_key,question)
                    if key in seen_questions:
                        continue
                    seen_questions.add(key)
                    raw = row['image']
                    payload = raw.get('bytes') or Path(raw['path']).read_bytes()
                    digest = digest_image(payload)
                    if digest in forbidden:
                        excluded['sft_image_overlap'] += 1
                        continue
                    payload_cache.setdefault(digest,payload)
                    pools[answer].append({'dataset':'POPE','subject':'object_presence','source_id':str(row.get('question_id',row.get('id',key))),
                        'question':question,'options':['yes','no'],'answer':answer,'image_sha256':digest,'image_source':image_key})
        if all(len({row['image_sha256'] for row in pools[key]}) >= 160 for key in ['yes','no']):
            break
    rng = random.Random(20261116)
    selected = []
    chosen_images = set()
    for label in ['yes','no']:
        rng.shuffle(pools[label])
        assert len(pools[label]) >= 64, {key:len(value) for key,value in pools.items()}
        chosen = []
        for candidate in pools[label]:
            if candidate['image_sha256'] not in chosen_images:
                chosen.append(candidate)
                chosen_images.add(candidate['image_sha256'])
            if len(chosen) == 64:
                break
        assert len(chosen) == 64, 'Not enough distinct non-training POPE images'
        selected.extend(chosen)
    rng.shuffle(selected)
    writer = ImageStoreWriter(ROOT)
    image_rows = {}
    rows = []
    def add(row,payload):
        digest = digest_image(payload)
        assert digest not in forbidden
        if digest not in image_rows:
            image_rows[digest] = writer.append(digest,payload)
        row.update(image_sha256=digest,image_row=image_rows[digest],image_store=str(ROOT / 'images.arrow'))
        rows.append(row)
    for row in selected:
        add(row,payload_cache[row['image_sha256']])
    for row in synthetic_examples():
        payload=row.pop('payload')
        row.pop('scoring',None)
        row.pop('evaluation_role',None)
        add(row,payload)
    writer.close()
    (ROOT / 'examples.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    manifest={'samples':len(rows),'unique_images':len(image_rows),'datasets':dict(Counter(row['dataset'] for row in rows)),
        'pope_answers':dict(Counter(row['answer'] for row in selected)), 'pope_subset':'random',
        'pope_repo':REPO,'pope_revision':info.sha,'source_files':files,'training_image_overlap':0,'excluded':dict(excluded),
        'seed':20261116,'note':'Small diagnostic subsets, not full official POPE scores. Synthetic cases reused from the prepared diagnostic design.'}
    (ROOT / 'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2),flush=True)


if __name__ == '__main__':
    prepare()
