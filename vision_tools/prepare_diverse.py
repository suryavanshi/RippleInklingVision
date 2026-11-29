"""Build and audit 100K train QAs with image-group disjoint holdouts on Modal."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from itertools import islice
import json
from pathlib import Path
import random
import time

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .diverse_recipe import (DOCVQA, FINEVISION, MAX_ANSWER_TOKENS, MAX_QUESTION_TOKENS,
                            RATING_KEYS, RECIPE, REVISIONS, ROOT, SEED, rating_eligible, split_files)
from .prepare import ImageStoreWriter
from .reference_protocol import sha256


def source_rows(repo, config, info):
    rng = random.Random(f'{SEED}:{repo}:{config}')
    files = split_files(info,config)
    rng.shuffle(files)
    for filename in files:
        print(json.dumps({'download':filename,'repo':repo}),flush=True)
        path = hf_hub_download(repo,filename,repo_type='dataset',revision=REVISIONS[repo])
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=64,use_threads=False):
                rows = batch.to_pylist()
                rng.shuffle(rows)
                for row in rows:
                    yield row, filename


def raw_pairs(row,repo,rejected):
    if repo == DOCVQA:
        answers = row.get('answers')
        if isinstance(answers,str):
            answers = [answers]
        if not answers:
            rejected['empty_answers'] += 1
            return []
        return [(str(row.get('question','')).strip()+'\nGive a brief answer.',str(answers[0]).strip(),None)]
    output = []
    for index, pair in enumerate(row.get('texts') or []):
        if not rating_eligible(row,index):
            rejected['quality_rating_below_4_or_missing'] += 1
            continue
        question = str(pair.get('user') or '').strip()
        answer = str(pair.get('assistant') or '').strip()
        if '<image>' in question or '<|im_' in question+answer or '<think>' in question:
            rejected['embedded_control_or_image_marker'] += 1
            continue
        output.append((question,answer,{key:row[key][index] for key in RATING_KEYS}))
    return output


def image_payload(row,repo):
    if repo == DOCVQA:
        raw = row['image']
    else:
        if len(row.get('images') or []) != 1:
            raise ValueError('Expected exactly one image')
        raw = row['images'][0]
    if isinstance(raw,bytes):
        return raw
    if raw.get('bytes'):
        return raw['bytes']
    return Path(raw['path']).read_bytes()


def candidate_rows(repo,config,info,tokenizer,rejected):
    """Decode in bounded, ordered batches; never queue a whole image dataset."""
    rows=iter(source_rows(repo,config,info))
    decoded_cache={}
    def decode(item):
        row,filename,pairs,number=item
        try:
            payload=image_payload(row,repo)
            signature=hashlib.sha256(payload).digest()
            cached=decoded_cache.get(signature)
            if cached is None:
                with Image.open(io.BytesIO(payload)) as image:
                    image=image.convert('RGB')
                    digest=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
                    cached=(digest,*image.size)
                decoded_cache[signature]=cached
            return pairs,payload,*cached,filename,number
        except (OSError,ValueError,KeyError,TypeError):
            return None
    scanned=0
    with ThreadPoolExecutor(max_workers=8) as pool:
        while batch:=list(islice(rows,64)):
            eligible=[]
            for row,filename in batch:
                scanned+=1
                pairs=[]
                for q,a,ratings in raw_pairs(row,repo,rejected):
                    qlen=len(tokenizer.encode(q,add_special_tokens=False))
                    alen=len(tokenizer.encode(a,add_special_tokens=False))
                    if not q.strip() or not a or qlen>MAX_QUESTION_TOKENS or alen>MAX_ANSWER_TOKENS:
                        rejected['long_or_empty_qa']+=1
                        continue
                    pairs.append((q,a,ratings,qlen,alen))
                if pairs:eligible.append((row,filename,pairs,scanned))
            for result in pool.map(decode,eligible):
                if result is None:rejected['decode_or_non_single_image']+=1
                else:yield result


def protected_hashes():
    protected, previous_train = set(),set()
    for path in [Path('/work/data/66000/validation.jsonl'),
                 *Path('/work/eval-data').glob('*/examples.jsonl')]:
        if path.exists():
            protected.update(json.loads(line)['image_sha256'] for line in path.read_text().splitlines())
    path = Path('/work/data/66000/train.jsonl')
    if path.exists():
        previous_train.update(json.loads(line)['image_sha256'] for line in path.read_text().splitlines())
    return protected,previous_train


def verify(root):
    train = [json.loads(line) for line in (root/'train.jsonl').read_text().splitlines()]
    val = [json.loads(line) for line in (root/'validation.jsonl').read_text().splitlines()]
    assert len(train) == 100000 and len(val) == len(RECIPE)*60
    th,vh = ({r['image_sha256'] for r in subset} for subset in [train,val])
    protected,previous_train = protected_hashes()
    assert not th & vh and not (th|vh) & protected and not vh & previous_train
    assert len({(r['image_sha256'],r['question']) for r in train+val}) == len(train)+len(val)
    with pa.memory_map(str(root/'images.arrow'),'r') as mapping:
        table = pa.ipc.open_file(mapping).read_all()
        assert len(table) >= len(th|vh) and table['image_bytes'].null_count == 0
        assert len(set(table['sha256'].to_pylist())) == len(table)
        assert all(table['sha256'][row['image_row']].as_py() == row['image_sha256'] for row in train+val)
    return train,val


def restore_partial(root):
    """Reuse curated QAs after a source-quota failure, preserving image offsets."""
    marker=root/'PARTIAL_READY.json'
    if not marker.exists():return [],[],ImageStoreWriter(root),{},{}
    info=json.loads(marker.read_text())
    assert sha256(root/'images.arrow')==info['images_sha256']
    quotas={config:quota for _,config,_,quota in RECIPE}
    selected=[]
    for split,limits in [('train',quotas),('validation',{name:60 for name in quotas})]:
        used=Counter();records=[]
        for line in (root/f'{split}.partial.jsonl').read_text().splitlines():
            row=json.loads(line);source=row['source']
            if source in limits and used[source]<limits[source]:
                records.append(row);used[source]+=1
        selected.append(records)
    previous=root/'images.previous.arrow'
    (root/'images.arrow').replace(previous)
    writer=ImageStoreWriter(root);indices={}
    with pa.memory_map(str(previous),'r') as mapping:
        reader=pa.ipc.open_file(mapping)
        for index in range(reader.num_record_batches):
            batch=reader.get_batch(index)
            for digest in batch.column(0).to_pylist():
                indices[digest]=writer.count;writer.count+=1
            writer.writer.write_batch(batch)
    print(json.dumps({'resumed_train_qas':len(selected[0]),'resumed_validation_qas':len(selected[1])}),flush=True)
    marker.unlink()
    return *selected,writer,indices,info.get('source_audit',{})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    args = parser.parse_args()
    root = Path(ROOT);root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists():
        verify(root)
        print((root/'manifest.json').read_text(),flush=True)
        return
    started = time.time()
    infos = {repo:HfApi().dataset_info(repo,revision=revision) for repo,revision in REVISIONS.items()}
    assert all(infos[repo].sha == revision for repo,revision in REVISIONS.items())
    tokenizer = AutoTokenizer.from_pretrained(args.model,trust_remote_code=True)
    rng = random.Random(SEED)
    protected,previous_train = protected_hashes()
    train,val,writer,image_indices,counts=restore_partial(root)
    assignments={r['image_sha256']:split for split,records in [('train',train),('validation',val)] for r in records}
    pair_seen={(r['image_sha256'],r['question']) for r in train+val}
    rejected=Counter()
    token_lengths={'question':[r['question_tokens'] for r in train+val],
                   'answer':[r['answer_tokens'] for r in train+val]}
    for repo,config,category,quota in RECIPE:
        nt=sum(r['source']==config for r in train);nv=sum(r['source']==config for r in val)
        seen_in_source=Counter(r['image_sha256'] for r in train+val if r['source']==config)
        if nt==quota and nv==60:
            counts[config]={**counts.get(config,{}),'train':nt,'validation':nv,'resumed':True}
            print(json.dumps({'source_resumed':config,'train':nt,'validation':nv}),flush=True)
            continue
        scanned = 0
        for pairs,payload,digest,width,height,filename,scanned in candidate_rows(repo,config,infos[repo],tokenizer,rejected):
            if digest in protected:
                rejected['protected_evaluation_or_old_validation_image'] += 1
                continue
            if digest not in assignments:
                assignments[digest] = 'validation' if nv < 60 and digest not in previous_train else 'train'
            split = assignments[digest]
            if split == 'validation' and (nv >= 60 or seen_in_source[digest]):
                continue
            if split == 'train' and (nt >= quota or seen_in_source[digest] >= 3):
                continue
            rng.shuffle(pairs)
            for question,answer,ratings,qlen,alen in pairs:
                if (digest,question) in pair_seen:
                    rejected['duplicate_image_question'] += 1
                    continue
                if (split == 'validation' and (nv >= 60 or seen_in_source[digest])) or (split == 'train' and (nt >= quota or seen_in_source[digest] >= 3)):
                    break
                pair_seen.add((digest,question))
                if digest not in image_indices:
                    image_indices[digest] = writer.append(digest,payload)
                item = {'image_store':str(root/'images.arrow'),'image_row':image_indices[digest],
                    'image_sha256':digest,'image_width':width,'image_height':height,
                    'source':config,'repository':repo,'revision':REVISIONS[repo],
                    'source_file':filename,'source_split':'train','category':category,
                    'question':question,'answer':answer,'question_tokens':qlen,'answer_tokens':alen,
                    'quality_ratings':ratings}
                (val if split == 'validation' else train).append(item)
                seen_in_source[digest] += 1
                if split == 'validation':nv += 1
                else:nt += 1
                token_lengths['question'].append(qlen);token_lengths['answer'].append(alen)
            if scanned % 1000 == 0:
                print(json.dumps({'source':config,'scanned':scanned,'train':nt,'validation':nv}),flush=True)
            if nt == quota and nv == 60:
                break
        if nt != quota or nv != 60:
            writer.close()
            for name,records in [('train',train),('validation',val)]:
                (root/f'{name}.partial.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            (root/'PARTIAL_READY.json').write_text(json.dumps({'images_sha256':sha256(root/'images.arrow'),
                'source_audit':counts,'failed_source':config,'quota':quota,'actual_train':nt},indent=2))
            raise RuntimeError(f'Insufficient quality-filtered {config}: train {nt}/{quota}, validation {nv}/60; do not silently change recipe')
        counts[config] = {'train':nt,'validation':nv,'scanned_rows':scanned}
        print(json.dumps({'source_complete':config,**counts[config]}),flush=True)
    writer.close()
    rng.shuffle(train);rng.shuffle(val)
    for name,records in [('train',train),('validation',val)]:
        (root/(name+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in records))
    verify(root)
    manifest = {'dataset':'diverse-100k-v1','revisions':REVISIONS,'samples':len(train),
        'validation_samples':len(val),'unique_train_images':len({r['image_sha256'] for r in train}),
        'unique_validation_images':len({r['image_sha256'] for r in val}),'seed':SEED,
        'train_sources':dict(Counter(r['source'] for r in train)),
        'train_categories':dict(Counter(r['category'] for r in train)),
        'source_audit':counts,'rejected_in_this_attempt':dict(rejected),
        'max_question_tokens':MAX_QUESTION_TOKENS,'max_answer_tokens':MAX_ANSWER_TOKENS,
        'quality_policy':'FineVision individual-turn visual dependency, image correspondence, relevance, formatting >=4; DocVQA/InfoVQA original human train answers',
        'max_train_qas_per_image_per_source':3,'validation_qas_per_image_per_source':1,
        'deduplication':'exact RGB dimensions/pixels and image/question; split assignment grouped globally by image',
        'protected_image_overlap':0,'validation_overlap_with_previous_training':0,
        'previous_recipe':json.loads(Path('/work/data/66000/manifest.json').read_text()),
        'token_quantiles':{k:np.quantile(v,[0,.5,.9,.99,1]).tolist() for k,v in token_lengths.items()},
        'sha256':{name:sha256(root/name) for name in ['train.jsonl','validation.jsonl','images.arrow']},
        'code_sha256':sha256(__file__),'recipe_sha256':sha256(Path(__file__).with_name('diverse_recipe.py')),
        'seconds':time.time()-started,'note':'Training splits only. 100K refers to QAs, not unique images. Near-duplicates and pretraining overlap are unknown; constituent source licenses apply.'}
    with pa.memory_map(str(root/'images.arrow'),'r') as mapping:
        manifest['stored_images']=len(pa.ipc.open_file(mapping).read_all())
    manifest['unused_stored_images']=manifest['stored_images']-len({r['image_sha256'] for r in train+val})
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (root/'images.previous.arrow').unlink(missing_ok=True)
    print(json.dumps(manifest,indent=2),flush=True)


if __name__ == '__main__':
    main()
