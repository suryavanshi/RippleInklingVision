"""Short-answer generation on 100 held-out DocVQA validation images."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import transformers
from transformers import StoppingCriteria,StoppingCriteriaList

from .checkpoint_eval_model import load_checkpoint
from .docvqa_metrics import score_generation
from .evaluation import paired_stats
from .prepare_docvqa import ROOT
from .reference_protocol import sha256
from .training_common import fingerprint

CONDITIONS=['image','wrong_image','text_only']
EXPECTED_PROJECTOR='3886f0a8530c6a51733b51f748bd8c5ec6179c65958057f1a2a74916587c9a99'


class DecodeHeartbeat(StoppingCriteria):
    """Report long decoding progress without changing any stopping decision."""
    def __init__(self,prompt_length,callback):
        self.prompt_length=prompt_length
        self.callback=callback
        self.last=0.

    def __call__(self,input_ids,scores,**kwargs):
        count=input_ids.shape[1]-self.prompt_length
        now=time.monotonic()
        if now-self.last>=30:
            self.callback(count)
            self.last=now
        return torch.zeros(input_ids.shape[0],dtype=torch.bool,device=input_ids.device)


def generate_answers(model,processor,questions,images,max_new_tokens=64,progress=None):
    # Reference answers never enter this function or the model prompt.
    assert len(questions)==len(images)
    messages=[]
    for question,image in zip(questions,images):
        prompt=question+'\nGive a brief answer.'
        content=prompt if image is None else [
            {'type':'image','image':image},{'type':'text','text':prompt}]
        messages.append([{'role':'user','content':content}])
    prompts=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
    pictures=[image for image in images if image is not None]
    inputs=processor(text=prompts,images=pictures or None,return_tensors='pt')
    device=model.get_input_embeddings().weight.device
    inputs=inputs.to(device)
    criteria=StoppingCriteriaList([DecodeHeartbeat(inputs['input_ids'].shape[1],progress)]) if progress else None
    output=model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,
        num_beams=1,use_cache=True,stopping_criteria=criteria,
        eos_token_id=processor.tokenizer.eos_token_id,pad_token_id=processor.tokenizer.pad_token_id)
    new=output[:,inputs['input_ids'].shape[1]:].tolist()
    result=[]
    for i,tokens in enumerate(new):
        eos=processor.tokenizer.eos_token_id
        ended=eos in tokens
        if ended:tokens=tokens[:tokens.index(eos)+1]
        result.append({'prediction':processor.decode(tokens,skip_special_tokens=True).strip(),
            'generated_token_ids':tokens,'generated_tokens':len(tokens),
            'hit_token_limit':not ended and len(tokens)>=max_new_tokens,
            'image_tokens':int(inputs['image_mask'][i].sum()) if pictures else 0})
    return result


def summarize(records):
    return {'samples':len(records),'anls':100*float(np.mean([r['anls'] for r in records])),
        'exact_match_correct':sum(r['exact_match'] for r in records),
        'exact_match':100*float(np.mean([r['exact_match'] for r in records])),
        'mean_generated_tokens':float(np.mean([r['generated_tokens'] for r in records])),
        'hit_token_limit':sum(r['hit_token_limit'] for r in records),
        'missing_final_answers':sum(r['final_answer_missing'] for r in records),
        'raw_anls':100*float(np.mean([r['raw_anls'] for r in records])),
        'raw_exact_match':100*float(np.mean([r['raw_exact_match'] for r in records])),
        'empty_predictions':sum(not r['prediction'] for r in records)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--max-new-tokens',type=int,default=64)
    parser.add_argument('--run',default='rippleinkling-docvqa100-epoch1-v1')
    args=parser.parse_args()
    started=time.time()
    assert args.batch_size>0 and 1<=args.max_new_tokens<=8192
    checkpoint=Path(args.checkpoint)
    state=json.loads((checkpoint/'trainer_state.json').read_text())
    assert state['global_step']==1563 and state['epoch']==1.
    assert sha256(checkpoint/'projector.safetensors')==EXPECTED_PROJECTOR
    data=json.loads((ROOT/'manifest.json').read_text())
    assert sha256(ROOT/'examples.jsonl')==data['examples_sha256']
    assert data['examples_sha256']=='38817b285b9c09b61973762f508ab9b73bc0eca424a10a0542d38c47e85a0379'
    rows=[json.loads(line) for line in (ROOT/'examples.jsonl').read_text().splitlines()]
    assert len(rows)==100 and len({r['image_sha256'] for r in rows})==100
    pictures=[]
    for row in rows:
        with Image.open(row['image']) as opened:image=opened.convert('RGB')
        assert hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()==row['image_sha256']
        pictures.append(image)
    output=Path('/work/evaluations')/args.run
    output.mkdir(parents=True,exist_ok=True)
    (output/'subset.jsonl').write_text((ROOT/'examples.jsonl').read_text())
    model,processor,checkpoint_info=load_checkpoint(args.model,checkpoint,torch.device('cuda',0),True)
    assert processor.tokenizer.eos_token_id==100265
    assert model.config.max_position_embeddings >= args.max_new_tokens+1400
    assert all(str(d) not in ['cpu','disk'] for d in model.hf_device_map.values())
    before=fingerprint(model)
    protocol={'metric':'ANLS and exact match, both 0–100',
        'normalization':'Lowercase and collapse whitespace; preserve punctuation and numeric formatting.',
        'anls':'Max over all references of 1-normalized_edit_distance if distance<0.5, else 0.',
        'answer_extraction':'Remove completed <think> blocks, then final/answer prefixes; unfinished reasoning has no final answer. No references used for parsing.',
        'prompt_suffix':'\nGive a brief answer.',
        'generation':f'Greedy, KV cache, {args.max_new_tokens}-token cap; no reference-answer prefill.',
        'max_new_tokens':args.max_new_tokens,'conditions':CONDITIONS,'batch_size':args.batch_size,
        'image_token_budget':processor.image_processor.max_image_tokens,
        'max_long_side':processor.image_processor.max_long_side,
        'wrong_image':'Next selected distinct image, resized to original dimensions; references remain unchanged.'}
    provenance={'data':data,'checkpoint':checkpoint_info,'protocol':protocol,
        'evaluation_code_sha256':sha256(__file__),
        'metric_code_sha256':sha256(Path(__file__).with_name('docvqa_metrics.py'))}
    marker=output/'provenance.json'
    if marker.exists():assert json.loads(marker.read_text())==provenance
    else:marker.write_text(json.dumps(provenance,indent=2))
    saved=[]
    predictions=output/'predictions.jsonl'
    if predictions.exists():
        saved=[json.loads(line) for line in predictions.read_text().splitlines() if line.strip()]
    completed={(r['condition'],r['index']) for r in saved}
    assert len(completed)==len(saved)
    with torch.inference_mode(),predictions.open('a') as writer:
        for condition in CONDITIONS:
            pending=[r['index'] for r in rows if (condition,r['index']) not in completed]
            for offset in range(0,len(pending),args.batch_size):
                indices=pending[offset:offset+args.batch_size]
                images=[]
                for index in indices:
                    picture=pictures[index]
                    if condition=='text_only':picture=None
                    elif condition=='wrong_image':picture=pictures[(index+1)%100].resize(picture.size,Image.Resampling.BICUBIC)
                    images.append(picture)
                batch_started=time.time()
                def heartbeat(tokens):
                    value={'status':'decoding','condition':condition,'completed':len(saved),'total':300,
                        'current_indices':indices,'tokens_in_current_batch':tokens,'max_new_tokens':args.max_new_tokens,
                        'batch_seconds':time.time()-batch_started,'elapsed_seconds':time.time()-started}
                    (output/'decode_progress.json').write_text(json.dumps(value,indent=2))
                    print(json.dumps(value),flush=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    answers=generate_answers(model,processor,[rows[i]['question'] for i in indices],images,
                        args.max_new_tokens,heartbeat if args.max_new_tokens>64 else None)
                for index,answer in zip(indices,answers):
                    row=rows[index]
                    record={'index':index,'question_id':row['question_id'],'question':row['question'],
                        'reference_answers':row['answers'],'condition':condition,'image_sha256':row['image_sha256'],
                        **answer,**score_generation(answer['prediction'],row['answers'])}
                    saved.append(record);writer.write(json.dumps(record)+'\n')
                writer.flush()
                progress={'status':'evaluating','condition':condition,'completed':len(saved),'total':300,
                    'batch_seconds':time.time()-batch_started,'elapsed_seconds':time.time()-started,
                    'condition_metrics':summarize([r for r in saved if r['condition']==condition])}
                (output/'progress.json').write_text(json.dumps(progress,indent=2))
                print(json.dumps(progress),flush=True)
                # An 8K continuation can run for much longer than the short-answer
                # check. Preserve completed batches without launching cloud compute.
                if args.max_new_tokens>64 and len(saved)%20==0:
                    try:
                        from .backup_lambda import main as backup
                        backup()
                    except Exception as error:
                        print(json.dumps({'backup_warning':str(error)}),flush=True)
    assert len(saved)==300
    assert sha256(checkpoint/'projector.safetensors')==EXPECTED_PROJECTOR
    assert fingerprint(model)==before
    metrics={c:summarize([r for r in saved if r['condition']==c]) for c in CONDITIONS}
    paired={}
    image={r['index']:r for r in saved if r['condition']=='image'}
    for condition in CONDITIONS[1:]:
        control={r['index']:r for r in saved if r['condition']==condition}
        differences=np.array([image[i]['anls']-control[i]['anls'] for i in range(100)])
        rng=np.random.default_rng(42)
        bootstrap=differences[rng.integers(0,100,(2000,100))].mean(-1)*100
        paired[condition]={'anls_difference_points':float(differences.mean()*100),
            'anls_difference_bootstrap_95_interval':np.quantile(bootstrap,[.025,.975]).tolist(),
            'exact_match':paired_stats({i:{'correct':r['exact_match']} for i,r in image.items()},
                                      {i:{'correct':r['exact_match']} for i,r in control.items()})}
    report={'created_at':datetime.now(timezone.utc).isoformat(),'samples':100,'scored_conditions':300,
        'passed':True,'provenance':provenance,'metrics':metrics,'paired_comparisons':paired,
        'seconds':time.time()-started,
        'weights_unchanged':True,'parameter_sentinels_unchanged':True,
        'gpu':torch.cuda.get_device_name(),'gpu_count':torch.cuda.device_count(),
        'runtime':{'torch':torch.__version__,'transformers':transformers.__version__},
        'peak_gpu_gib':[torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())],
        'limitations':data['limitations']+[f'Generation capped at {args.max_new_tokens} tokens; capped outputs and missing final answers remain in the denominator.',
            'Wrong documents can contain coincidentally matching answers. No external OCR text is supplied.']}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    lines=['# DocVQA: one-epoch RippleInkling checkpoint','','100 official-validation questions on distinct images.','',
        '| Condition | ANLS | Exact match | Token-limit hits |','|---|---:|---:|---:|']
    for condition,values in metrics.items():
        lines.append(f"| {condition} | {values['anls']:.2f} | {values['exact_match_correct']}/100 | {values['hit_token_limit']} |")
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    (output/'progress.json').write_text(json.dumps({'status':'completed','completed':300,'total':300,'metrics':metrics},indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
