"""Load and generate from a complete local or Hub checkpoint, keeping all weights on Lambda."""
import argparse
import gc
import json
import os
from pathlib import Path

from huggingface_hub import HfApi,snapshot_download
from PIL import Image
from safetensors.torch import load_file
import torch
from transformers import AutoConfig,AutoImageProcessor,AutoModelForCausalLM,AutoProcessor

from .export_hf import sha256
from .publish_early_hf import PROJECTOR


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--report',required=True,type=Path)
    parser.add_argument('--revision')
    parser.add_argument('--reuse-export',type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=parser.parse_args()
    if os.uname().sysname!='Linux':raise RuntimeError('Full weights must remain on the cloud host')
    assert sha256(args.checkpoint/'projector.safetensors')==PROJECTOR
    if args.reuse_export:
        info=HfApi().model_info(args.model,revision=args.revision,files_metadata=True)
        snapshot=Path(snapshot_download(args.model,revision=args.revision,
            allow_patterns=['*.py','*.json','*.jinja','*.txt','*.md','*.svg','*LICENSE','LICENSE']))
        exported=json.loads((args.reuse_export/'EXPORT_COMPLETE.json').read_text())
        siblings={entry.rfilename:entry for entry in info.siblings}
        for shard in exported['shards']:
            name=shard['name'];entry=siblings[name]
            assert entry.size==shard['bytes'] and entry.lfs is not None
            assert sha256(args.reuse_export/name)==entry.lfs.sha256
            target=snapshot/name
            if not target.exists():os.link(args.reuse_export/name,target)
        print(json.dumps({'hub_revision':info.sha,'verified_weight_shards':len(exported['shards']),
                          'weights_reused_from_verified_cloud_export':True}),flush=True)
    common={'trust_remote_code':True}
    if args.revision:common['revision']=args.revision
    config=AutoConfig.from_pretrained(args.model,**common)
    assert config.vision_encoder_type=='inkling2' and config.projector_hidden_size==4864
    processor=AutoProcessor.from_pretrained(args.model,use_fast=False,**common)
    image_processor=AutoImageProcessor.from_pretrained(args.model,use_fast=False,**common)
    assert image_processor.max_image_tokens==1024 and image_processor.max_long_side==1280
    assert image_processor.patch_size==20 and processor.tokenizer.eos_token_id==100265
    if args.device=='cpu':
        torch.set_num_threads(16)
        placement={'device_map':{'':'cpu'}}
    else:
        placement={'device_map':'balanced','max_memory':{i:int(torch.cuda.get_device_properties(i).total_memory*.85)
                   for i in range(torch.cuda.device_count())}}
    model,loading=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,
        output_loading_info=True,**placement,**common)
    assert not loading['missing_keys'] and not loading['unexpected_keys'] and not loading.get('mismatched_keys')
    if args.device=='cuda':assert all(str(d) not in ['cpu','disk'] for d in model.hf_device_map.values())
    else:assert all(str(d)=='cpu' for d in model.hf_device_map.values())
    model.eval().requires_grad_(False)
    expected=load_file(str(args.checkpoint/'projector.safetensors'))
    for name,value in model.projector.state_dict().items():
        assert value.dtype==torch.float32 and torch.equal(value.detach().cpu(),expected[name])
    assert sum(p.numel() for p in model.projector.parameters())==44838656
    assert sum(p.numel() for p in model.vision_tower.parameters())==292041728
    messages=[{'role':'user','content':[{'type':'image','image':Image.new('RGB',(80,80),'white')},
                                      {'type':'text','text':'What is shown? Give a brief answer.'}]}]
    inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
        return_dict=True,return_tensors='pt').to(model.get_input_embeddings().weight.device)
    with torch.inference_mode(),torch.autocast(args.device,dtype=torch.bfloat16):
        logits=model(**inputs,use_cache=False,logits_to_keep=1).logits
        assert torch.isfinite(logits).all()
        generated=model.generate(**inputs,max_new_tokens=2,do_sample=False,use_cache=True)
    assert inputs['input_ids'].shape[1]<generated.shape[1]<=inputs['input_ids'].shape[1]+2
    result={'passed':True,'model':args.model,'revision':args.revision,
        'trust_remote_code':True,'verification_device':args.device,'processor_loaded':True,'image_processor_loaded':True,
        'strict_weight_loading':True,'projector_fp32_exact':True,'projector_sha256':PROJECTOR,
        'finite_image_logits':True,'cached_image_generation':True,'parameter_count':sum(p.numel() for p in model.parameters())}
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    del model;gc.collect();torch.cuda.empty_cache()
    if args.reuse_export and os.environ.get('RIPPLE_PUBLISH_AFTER_VERIFY')=='1':
        from .release_early_hf import release
        release(args.report)


if __name__=='__main__':main()
