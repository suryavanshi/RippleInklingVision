"""Range-extract only BF16 ViT tensors on the Linux training host."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import urllib.request

from PIL import Image
from safetensors.torch import save_file
import torch

from hf_model.inkling import InklingTower
from .inkling import REPO,REVISION,ROOT,processor
from .reference_protocol import sha256


def get_range(url,start,end):
    request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(request,timeout=180) as response:
        if response.status!=206:raise RuntimeError('Server did not honor bounded byte-range extraction')
        content_range=response.headers.get('Content-Range','')
        assert content_range.startswith(f'bytes {start}-{end}/'),content_range
        data=response.read(end-start+1)
    assert len(data)==end-start+1
    return data


def main():
    if os.uname().sysname != 'Linux':
        raise RuntimeError('Extract pretrained vision weights on the Linux training host')
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'complete.json').exists():
        marker=json.loads((ROOT/'complete.json').read_text())
        assert marker['revision']==REVISION and marker['passed']
        assert marker['vision_sha256']==sha256(ROOT/'vision.safetensors')
        print(json.dumps(marker,indent=2),flush=True);return
    origin=f'https://huggingface.co/{REPO}/resolve/{REVISION}/'
    raw=json.loads(urllib.request.urlopen(origin+'config.json').read())['vision_config']
    index=json.loads(urllib.request.urlopen(origin+'model.safetensors.index.json').read())['weight_map']
    names=[key for key in index if key.startswith('model.visual.backbone.')]
    shards={index[key] for key in names}
    assert len(shards)==1 and len(names)==420
    url=origin+next(iter(shards))
    size=struct.unpack('<Q',get_range(url,0,7))[0]
    assert 0<size<16000000
    header=json.loads(get_range(url,8,7+size))
    selected={key:header[key] for key in names}
    assert all(value['dtype']=='BF16' for value in selected.values())
    begin=min(v['data_offsets'][0] for v in selected.values())
    end=max(v['data_offsets'][1] for v in selected.values())
    assert end-begin==sum(v['data_offsets'][1]-v['data_offsets'][0] for v in selected.values())
    print(json.dumps({'event':'download_backbone_only','bytes':end-begin,'tensors':len(names),'source_shard':next(iter(shards))}),flush=True)
    block=get_range(url,8+size+begin,8+size+end-1)
    block_hash=hashlib.sha256(block).hexdigest()
    state={}
    for key,value in selected.items():
        a,b=value['data_offsets']
        tensor=torch.frombuffer(bytearray(memoryview(block)[a-begin:b-begin]),dtype=torch.bfloat16)
        state[key.removeprefix('model.visual.')]=tensor.reshape(value['shape'])
    del block
    parameters=sum(value.numel() for value in state.values())
    assert parameters==292041728
    save_file(state,str(ROOT/'vision.safetensors'),metadata={'format':'pt'})
    (ROOT/'config.json').write_text(json.dumps(raw,indent=2))
    (ROOT/'LICENSE').write_text('Apache License 2.0; source model: '+origin+'README.md\nSee https://www.apache.org/licenses/LICENSE-2.0\n')
    tower=InklingTower(raw,dtype=torch.bfloat16)
    tower.load_state_dict(state,strict=True);tower.eval().requires_grad_(False)
    torch.set_num_threads(4)
    image_processor=processor()
    inputs=image_processor([Image.new('RGB',(80,120),'red'),Image.new('RGB',(80,120),'blue')])
    with torch.no_grad():features=tower(**inputs)
    assert [list(feature.shape) for feature in features]==[[6,4,1024],[6,4,1024]]
    assert all(torch.isfinite(feature).all() for feature in features)
    difference=(features[0].float()-features[1].float()).square().mean().sqrt().item()
    assert difference>0
    marker={'repo':REPO,'revision':REVISION,'parameters':parameters,'tensors':len(state),
        'dtype':'BF16','downloaded_weight_bytes':end-begin,'downloaded_language_weights':False,
        'source_shards':sorted(shards),'source_block_sha256':block_hash,
        'vision_sha256':sha256(ROOT/'vision.safetensors'),'passed':True,'strict_weight_load':True,
        'feature_shapes':[list(feature.shape) for feature in features],'red_blue_feature_rms_difference':difference,
        'preprocessing':'native 20px patches, 2x2 merging; <=1024 tokens / 1280px; [-1,1] RGB with native -1 pixel padding',
        'code_sha256':sha256(__file__)}
    (ROOT/'complete.json').write_text(json.dumps(marker,indent=2))
    print(json.dumps(marker,indent=2),flush=True)


if __name__=='__main__':main()
