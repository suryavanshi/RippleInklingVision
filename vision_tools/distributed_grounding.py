"""Fixed 100-image development probe evaluated collectively with the frozen FSDP model."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import time

from PIL import Image
import pyarrow as pa
import torch
import torch.distributed as dist

from hf_model.processing_ripple_vision import RippleVisionProcessor
from .evaluate_grounding import CONDITIONS, choice_token_groups
from .evaluation import paired_stats, restricted_choice_scores
from .quick_subset import sample_indices
from .reference_protocol import sha256
from .training_common import validation_rounds


@torch.no_grad()
def evaluate(model, projector, tokenizer, image_processor, device, run, step):
    started=time.time(); rank=dist.get_rank(); world=dist.get_world_size()
    root=Path('/work/eval-data/fast-grounding-v1')
    rows=[json.loads(line) for line in (root/'examples.jsonl').read_text().splitlines()]
    selected=sample_indices(rows,100)
    processor=RippleVisionProcessor(image_processor,tokenizer)
    with pa.memory_map(str(root/'images.arrow'),'r') as mapping:
        table=pa.ipc.open_file(mapping).read_all()
        pictures=[]
        for row in rows:
            with Image.open(io.BytesIO(table['image_bytes'][row['image_row']].as_py())) as image:
                pictures.append(image.convert('RGB'))
    def target(row):return row['answer'] if row['dataset']=='POPE' else row['options'][ord(row['answer'])-65]
    donors={}
    for index,row in enumerate(rows):
        candidates=[i for i,other in enumerate(rows) if other['dataset']==row['dataset']
            and other['image_sha256']!=row['image_sha256'] and other['subject']==row['subject']
            and target(other)!=target(row) and (row['dataset']!='POPE' or other['question']==row['question'])]
        if not candidates:candidates=[i for i,other in enumerate(rows) if other['dataset']==row['dataset']
                                     and other['image_sha256']!=row['image_sha256']]
        donors[index]=candidates[index%len(candidates)]
    wrapped=model.projector
    random_projector=deepcopy(projector)
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(20261116)
        for module in random_projector.modules():
            if hasattr(module,'reset_parameters'):module.reset_parameters()
    random_projector.requires_grad_(False)
    was_training=model.training;model.eval();local=[]
    try:
        for condition in CONDITIONS:
            model.projector=random_projector if condition=='random_projector' else wrapped
            # Pad forward rounds equally across ranks, then discard dummy predictions.
            for slot,valid in validation_rounds(len(selected),world,rank):
                index=selected[slot]
                row=rows[index]
                if row['dataset']=='POPE':prompt=row['question']+'\nAnswer yes or no.'
                else:prompt=row['question']+'\nChoices:\n'+'\n'.join(
                    f'{chr(65+i)}. {option}' for i,option in enumerate(row['options']))+'\nAnswer with the letter.'
                picture=None
                if condition=='text_only':content=prompt
                else:
                    picture=pictures[index]
                    if condition=='wrong_image':picture=pictures[donors[index]].resize(picture.size,Image.Resampling.BICUBIC)
                    content=[{'type':'image','image':picture},{'type':'text','text':prompt}]
                text=processor.apply_chat_template([{'role':'user','content':content}],
                                                   add_generation_prompt=True,tokenize=False)+'Answer:'
                inputs=processor(text=text,images=[picture] if picture is not None else None,return_tensors='pt').to(device)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    if picture is None:
                        output=model.llm(input_ids=inputs['input_ids'],attention_mask=inputs['attention_mask'],
                                         use_cache=False,logits_to_keep=1)
                    else:
                        embeds=model.embed(inputs['input_ids'],inputs['image_mask'],inputs['pixel_values'],inputs['grid_thws'])
                        output=model.llm(inputs_embeds=embeds,attention_mask=inputs['attention_mask'],
                                         use_cache=False,logits_to_keep=1)
                logits=output.logits[0,-1].float()
                assert torch.isfinite(logits).all()
                labels,groups=choice_token_groups(tokenizer,row)
                probabilities,mass=restricted_choice_scores(logits,groups)
                if valid:
                    prediction=labels[int(probabilities.argmax())]
                    local.append({'index':index,'dataset':row['dataset'],'subject':row['subject'],
                        'source_id':row['source_id'],'image_sha256':row['image_sha256'],
                        'condition':condition,'answer':row['answer'],'prediction':prediction,
                        'correct':prediction==row['answer'],'total_candidate_probability_mass':float(mass)})
        gathered=[None]*world
        dist.all_gather_object(gathered,local)
        if rank==0:
            predictions=sorted([row for part in gathered for row in part],key=lambda row:(row['condition'],row['index']))
            assert len(predictions)==400
            buckets=defaultdict(list)
            for row in predictions:
                buckets[(row['dataset'],row['condition'])].append(row)
                if row['dataset']=='SyntheticPerception':buckets[(row['dataset']+'/'+row['subject'],row['condition'])].append(row)
            metrics=[];paired=[]
            for (dataset,condition),values in sorted(buckets.items()):
                correct=sum(row['correct'] for row in values)
                metrics.append({'dataset':dataset,'condition':condition,'correct':correct,
                    'samples':len(values),'restricted_choice_accuracy':correct/len(values)})
                if condition=='image':
                    for control in CONDITIONS[1:]:paired.append({'dataset':dataset,'control':control,**paired_stats(
                        {row['index']:row for row in values},
                        {row['index']:row for row in buckets[(dataset,control)]})})
            report={'training_step':step,'training_complete':step>=3126,'samples':100,'scored_conditions':400,
                'image_budget':image_processor.max_image_tokens,'max_long_side':image_processor.max_long_side,
                'selection_sha256':hashlib.sha256(json.dumps(selected).encode()).hexdigest(),
                'data_sha256':sha256(root/'examples.jsonl'),'metrics':metrics,'paired_comparisons':paired,
                'runtime':'native_frozen_fsdp','world_size':world,'seconds':time.time()-started,
                'note':'Repeated fixed development subset; next-token restricted choices, not official benchmark scores.'}
            directory=Path(run)/'grounding'/f'step-{step}';directory.mkdir(parents=True,exist_ok=True)
            (directory/'report.json').write_text(json.dumps(report,indent=2))
            (directory/'predictions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in predictions))
            print(json.dumps({'grounding_probe':{'step':step,'metrics':[row for row in metrics if '/' not in row['dataset']]}}),flush=True)
    finally:
        model.projector=wrapped;model.train(was_training)
    dist.barrier()
