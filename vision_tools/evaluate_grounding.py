"""Fast restricted-choice grounding scores: one prefill, no iterative decoding."""
import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import io
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import pyarrow as pa
from safetensors.torch import load_file
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoProcessor

from .evaluation import paired_stats, wilson, restricted_choice_scores
from .export_hf import sha256
from .quick_subset import sample_indices

CONDITIONS = ['image', 'wrong_image', 'text_only', 'random_projector']
PROTOCOL = {'metric':'restricted-choice accuracy from next-token logits',
    'assistant_prefill':'Answer:', 'generation':False, 'image_budget':1024,'max_long_side':1280,
    'inference_microbatch':8,'pope_candidate_forms':[' yes',' Yes',' no',' No'],
    'synthetic_candidates':'space + choice letter', 'conditions':CONDITIONS,
    'random_projector_seed':20261116,
    'note':'Fast perception diagnostic; does not measure unrestricted generated answers or reasoning.'}


def choice_token_groups(tokenizer, row):
    labels = ['yes','no'] if row['dataset']=='POPE' else [chr(65+i) for i in range(len(row['options']))]
    groups = []
    for label in labels:
        forms = [' '+label,' '+label.capitalize()] if row['dataset']=='POPE' else [' '+label]
        ids = [tokenizer.encode(value,add_special_tokens=False) for value in forms]
        if not all(len(value)==1 for value in ids):
            raise ValueError('Choice forms must be one token for this fast metric')
        groups.append(sorted({value[0] for value in ids}))
    if len({token for group in groups for token in group}) != sum(map(len,groups)):
        raise ValueError('Choice token groups overlap')
    return labels, groups


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--run',default='fast-grounding-v1')
    parser.add_argument('--image-token-budget',type=int)
    parser.add_argument('--max-long-side',type=int)
    parser.add_argument('--model-parallel',action='store_true')
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--sample-count',type=int,default=224,choices=[100,224])
    parser.add_argument('--checkpoint-only',action='store_true')
    args=parser.parse_args()
    start=time.time()
    root=Path('/work/eval-data/fast-grounding-v1')
    output=Path('/work/evaluations')/args.run
    output.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(line) for line in (root/'examples.jsonl').read_text().splitlines()]
    selected_indices=sample_indices(rows,args.sample_count)
    checkpoint_provenance=None
    device=torch.device('cuda',0)
    model=None
    if args.checkpoint_only:
        from .checkpoint_eval_model import load_checkpoint
        model,processor,checkpoint_provenance=load_checkpoint(args.model,args.checkpoint,device,args.model_parallel)
    else:
        processor=AutoProcessor.from_pretrained(args.model,trust_remote_code=True,use_fast=False)
    if args.image_token_budget is not None:processor.image_processor.max_image_tokens=args.image_token_budget
    if args.max_long_side is not None:processor.image_processor.max_long_side=args.max_long_side
    assert args.batch_size>0
    protocol={**PROTOCOL,'image_budget':processor.image_processor.max_image_tokens,
              'inference_microbatch':args.batch_size,'model_parallel':args.model_parallel,
              'sample_count':len(selected_indices),'selection_seed':20261129,
              'max_long_side':processor.image_processor.max_long_side,
              'vision_encoder_type':'inkling2'}
    provenance={'protocol':protocol,'data_sha256':sha256(root/'examples.jsonl'),
        'image_store_sha256':sha256(root/'images.arrow'),
        'selected_indices':selected_indices,
        'selection_sha256':hashlib.sha256(json.dumps(selected_indices).encode()).hexdigest(),
        'model_export_sha256':None if args.checkpoint_only else sha256(Path(args.model)/'EXPORT_COMPLETE.json'),
        'checkpoint':checkpoint_provenance,
        'evaluation_code_sha256':sha256(__file__),
        'scoring_code_sha256':sha256(Path(__file__).with_name('evaluation.py'))}
    if (output/'report.json').exists():
        assert json.loads((output/'report.json').read_text())['provenance']==provenance
        print((output/'report.json').read_text(),flush=True)
        return
    original=sha256(Path(args.checkpoint)/'projector.safetensors')
    placement={'device_map':{'':device}}
    if args.model_parallel:
        placement={'device_map':'balanced','max_memory':{index:int(torch.cuda.get_device_properties(index).total_memory*.80)
                    for index in range(torch.cuda.device_count())}}
    loading={'missing_keys':[],'unexpected_keys':[],'mismatched_keys':[]}
    if model is None:
        model,loading=AutoModelForCausalLM.from_pretrained(args.model,trust_remote_code=True,
            torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,output_loading_info=True,**placement)
    assert all(str(value) not in ['cpu','disk'] for value in getattr(model,'hf_device_map',{}).values())
    assert not loading['missing_keys'] and not loading['unexpected_keys'] and not loading.get('mismatched_keys'),loading
    model.eval().requires_grad_(False)
    saved=load_file(str(Path(args.checkpoint)/'projector.safetensors'))
    assert all(torch.equal(saved[key],value.detach().cpu()) for key,value in model.projector.state_dict().items())
    trained=model.projector
    random_projector=deepcopy(trained)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(20261116)
        for module in random_projector.modules():
            if hasattr(module,'reset_parameters'): module.reset_parameters()
    random_projector.requires_grad_(False)
    donors={}
    def target(row):
        return row['answer'] if row['dataset']=='POPE' else row['options'][ord(row['answer'])-65]
    for index,row in enumerate(rows):
        candidates=[i for i,other in enumerate(rows) if other['dataset']==row['dataset']
            and other['image_sha256']!=row['image_sha256'] and other['subject']==row['subject']
            and target(other)!=target(row) and (row['dataset']!='POPE' or other['question']==row['question'])]
        guaranteed=bool(candidates)
        if not candidates:
            candidates=[i for i,other in enumerate(rows) if other['dataset']==row['dataset'] and other['image_sha256']!=row['image_sha256']]
        donors[index]=(candidates[index%len(candidates)],guaranteed)
    all_predictions=[]
    with pa.memory_map(str(root/'images.arrow'),'r') as mapping, torch.inference_mode(), (output/'predictions.jsonl').open('w') as writer:
        table=pa.ipc.open_file(mapping).read_all()
        pictures=[]
        for row in rows:
            with Image.open(io.BytesIO(table['image_bytes'][row['image_row']].as_py())) as image:
                pictures.append(image.convert('RGB'))
        for condition in CONDITIONS:
            model.projector=random_projector if condition=='random_projector' else trained
            for offset in range(0,len(selected_indices),args.batch_size):
                indices=selected_indices[offset:offset+args.batch_size]
                conversations,images=[],[]
                for index in indices:
                    row=rows[index]
                    if row['dataset']=='POPE':
                        prompt=row['question']+'\nAnswer yes or no.'
                    else:
                        prompt=row['question']+'\nChoices:\n'+'\n'.join(f'{chr(65+i)}. {option}' for i,option in enumerate(row['options']))+'\nAnswer with the letter.'
                    if condition=='text_only':
                        content=prompt
                    else:
                        picture=pictures[index]
                        if condition=='wrong_image':
                            picture=pictures[donors[index][0]].resize(picture.size,Image.Resampling.BICUBIC)
                        images.append(picture)
                        content=[{'type':'image','image':picture},{'type':'text','text':prompt}]
                    conversations.append([{'role':'user','content':content}])
                prompts=processor.apply_chat_template(conversations,add_generation_prompt=True,tokenize=False)
                inputs=processor(text=[prompt+'Answer:' for prompt in prompts],images=images or None,return_tensors='pt').to(device)
                began=time.time()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1].float()
                for batch_index,index in enumerate(indices):
                    row=rows[index]
                    labels,groups=choice_token_groups(processor.tokenizer,row)
                    probabilities,mass=restricted_choice_scores(logits[batch_index],groups)
                    prediction=labels[int(probabilities.argmax())]
                    record={'index':index,'dataset':row['dataset'],'subject':row['subject'],'source_id':row['source_id'],
                        'image_sha256':row['image_sha256'],'condition':condition,'answer':row['answer'],
                        'prediction':prediction,'correct':prediction==row['answer'],
                        'conditional_choice_probabilities':dict(zip(labels,probabilities.cpu().tolist())),
                        'total_candidate_probability_mass':float(mass),
                        'wrong_image_annotated_opposite_target':donors[index][1] if condition=='wrong_image' else None,
                        'image_tokens':int(inputs['image_mask'][batch_index].sum()) if 'image_mask' in inputs else 0}
                    all_predictions.append(record)
                    writer.write(json.dumps(record)+'\n')
                writer.flush()
                print(json.dumps({'condition':condition,'completed':offset+len(indices),'total':len(selected_indices),'batch_seconds':time.time()-began}),flush=True)
    model.projector=trained
    assert sha256(Path(args.checkpoint)/'projector.safetensors')==original
    grouped=defaultdict(list)
    for row in all_predictions:
        grouped[(row['dataset'],row['condition'])].append(row)
        if row['dataset']=='SyntheticPerception': grouped[(row['dataset']+'/'+row['subject'],row['condition'])].append(row)
    metrics,paired=[],[]
    for (dataset,condition),subset in sorted(grouped.items()):
        correct=sum(row['correct'] for row in subset)
        metric={'dataset':dataset,'condition':condition,'samples':len(subset),'correct':correct,
            'restricted_choice_accuracy':correct/len(subset),'wilson_95_interval':wilson(correct,len(subset)),
            'median_candidate_probability_mass':float(np.median([r['total_candidate_probability_mass'] for r in subset]))}
        if dataset=='POPE':
            tp=sum(r['prediction']=='yes' and r['answer']=='yes' for r in subset)
            fp=sum(r['prediction']=='yes' and r['answer']=='no' for r in subset)
            fn=sum(r['prediction']=='no' and r['answer']=='yes' for r in subset)
            metric.update(precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn),
                          yes_ratio=sum(r['prediction']=='yes' for r in subset)/len(subset))
        metrics.append(metric)
        if condition=='image':
            for control in CONDITIONS[1:]:
                paired.append({'dataset':dataset,'control':control,**paired_stats(
                    {r['index']:r for r in subset},{r['index']:r for r in grouped[(dataset,control)]})})
    report={'created_at':datetime.now(timezone.utc).isoformat(),'samples':len(selected_indices),'scored_conditions':len(all_predictions),
        'training_checkpoint':checkpoint_provenance,
        'protocol':protocol,'provenance':provenance,'data':json.loads((root/'manifest.json').read_text()),
        'metrics':metrics,'paired_comparisons':paired,'loading_info':loading,'projector_tensors_exact':True,
        'weights_unchanged':True,'projector_sha256':original,'gpu':torch.cuda.get_device_name(),
        'runtime':{'torch':torch.__version__,'transformers':transformers.__version__},
        'peak_gpu_gib':torch.cuda.max_memory_allocated()/2**30,'seconds':time.time()-start,
        'wrong_image_annotated_opposite_target_fraction':sum(r['wrong_image_annotated_opposite_target'] for r in all_predictions if r['condition']=='wrong_image')/len(selected_indices),
        'limitations':['Restricted-choice diagnostic, not free-generation or reasoning accuracy.','Small POPE random subset, not official full benchmark.',
            'Synthetic cases do not establish natural-image generalization.','Exact RGB training overlap excluded; near-duplicates and foundation pretraining overlap are unknown.']}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    lines=['# Fast RippleVision grounding check','','Metric: restricted-choice accuracy, no generated reasoning.','',
        '| Dataset | Correct image | Wrong image | Text only | Random projector |','|---|---:|---:|---:|---:|']
    for dataset in sorted({r['dataset'] for r in metrics}):
        values=[next(r['restricted_choice_accuracy'] for r in metrics if r['dataset']==dataset and r['condition']==c) for c in CONDITIONS]
        lines.append('| '+dataset+' | '+' | '.join(f'{value:.1%}' for value in values)+' |')
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
