"""Inkling packing, frozen gradients, and HF remote-code round trips."""
import tempfile
import unittest
import io
import json
from pathlib import Path
from contextlib import redirect_stdout

import torch
from PIL import Image
from transformers import AutoModelForCausalLM,AutoProcessor

from hf_model.configuration_ripple_vision import RippleVisionConfig
from hf_model.modeling_ripple_vision import RippleVisionForConditionalGeneration
from hf_model.processing_ripple_vision import RippleVisionProcessor
from hf_model.inkling import InklingTower,InklingProjector
from .inkling import processor
from .data import encode,Collator
from .model import RippleVision
from .training_common import image_token_count
from . import test_hf as fixtures
from upstream.configuration_ricursive import RicursiveConfig
from upstream.modeling_ricursive import RicursiveForCausalLM
from safetensors.torch import save_file
from .export_hf import export,sha256


class InklingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.HuggingFaceTests.setUpClass()
        cls.tokenizer=fixtures.HuggingFaceTests.tokenizer
        cls.text_config=fixtures.HuggingFaceTests.text_config
        cls.vision=dict(hidden_size=32,num_hidden_layers=2,num_attention_heads=4,mlp_ratio=2.,
            posemb_grid_size=4,native_patch_size=20,adapter_merge_size=2,layer_norm_eps=1e-5,
            projection_hidden_dim=128,projector_bias=False)

    def setUp(self):
        torch.manual_seed(42)
        self.model=RippleVisionForConditionalGeneration(RippleVisionConfig(vision_config=self.vision,
            vision_encoder_type='inkling2',projector_hidden_size=64,**self.text_config)).eval()
        self.image_processor=processor()
        self.processor=RippleVisionProcessor(self.image_processor,self.tokenizer)
        self.picture=Image.new('RGB',(80,120),'red')

    def test_exact_parameter_budget(self):
        with torch.device('meta'):projector=InklingProjector()
        self.assertEqual(sum(p.numel() for p in projector.parameters()),44838656)

    def test_processor_grid_budget_and_native_padding(self):
        for size in [(512,512),(1280,1280),(1200,1800),(31,900),(8,19)]:
            result=self.image_processor(Image.new('RGB',size))
            tokens=int(result['grid_thws'].prod().item()//4)
            self.assertEqual(tokens,image_token_count(*size,side=1280,patch_size=20))
            self.assertLessEqual(tokens,1024)
        pixels=self.image_processor(Image.new('RGB',(41,61),'black'))['pixel_values']
        self.assertAlmostEqual(float(pixels.min()),-1-2/255,places=6)
        alpha=self.image_processor(Image.new('RGBA',(80,80),(255,0,0,0)))['pixel_values']
        torch.testing.assert_close(alpha[0,:,0,0],torch.full((3,),.6),rtol=0,atol=1e-6)
        torch.testing.assert_close(alpha[0,:,0,8],torch.full((3,),.2),rtol=0,atol=1e-6)

    def test_images_are_independent_and_merged_in_native_order(self):
        images=[self.picture,Image.new('RGB',(120,80),'blue')]
        tower=self.model.vision_tower
        with torch.no_grad():
            together=tower(**self.image_processor(images))
            separately=[tower(**self.image_processor(image))[0] for image in images]
        self.assertEqual([list(f.shape) for f in together],[[6,4,32],[6,4,32]])
        for actual,expected in zip(together,separately):torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_original_loss_parity_and_only_projector_gradients(self):
        old=RippleVision(RicursiveForCausalLM(RicursiveConfig(**self.text_config)),
                         InklingTower(self.vision),InklingProjector(32,64,32)).eval()
        old.llm.load_state_dict({k:v for k,v in self.model.state_dict().items() if k.startswith(('model.','lm_head.'))})
        old.vision.load_state_dict(self.model.vision_tower.state_dict())
        old.projector.load_state_dict(self.model.projector.state_dict())
        row=encode(self.tokenizer,'What color?','red',6);row.update(self.image_processor(self.picture))
        batch=Collator(self.tokenizer.pad_token_id)([row])
        loss=self.model(**batch,loss_only=True).loss
        torch.testing.assert_close(loss,old(**batch)['loss'],rtol=1e-6,atol=1e-6)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.model.projector.parameters()))
        self.assertTrue(any(p.grad.abs().sum()>0 for p in self.model.projector.parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.model.parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.vision_tower.parameters()))

    def test_remote_code_processor_generation_and_fp32_projector(self):
        messages=[{'role':'user','content':[{'type':'image','image':self.picture},{'type':'text','text':'What color?'}]}]
        with tempfile.TemporaryDirectory() as target:
            self.model.save_pretrained(target);self.processor.save_pretrained(target)
            loaded=AutoModelForCausalLM.from_pretrained(target,trust_remote_code=True,torch_dtype=torch.bfloat16)
            loaded_processor=AutoProcessor.from_pretrained(target,trust_remote_code=True,use_fast=False)
            self.assertEqual(loaded.config.vision_encoder_type,'inkling2')
            self.assertEqual(loaded_processor.image_processor.patch_size,20)
            self.assertEqual(loaded_processor.image_processor.max_long_side,1280)
            self.assertEqual(loaded_processor.image_processor.padding_value,-1)
            for key,value in loaded.projector.state_dict().items():
                self.assertEqual(value.dtype,torch.float32)
                torch.testing.assert_close(value,self.model.projector.state_dict()[key],rtol=0,atol=0)
            inputs=loaded_processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                       return_dict=True,return_tensors='pt')
            result=loaded.generate(**inputs,max_new_tokens=2,do_sample=False,use_cache=True)
            self.assertEqual(result.shape[-1],inputs['input_ids'].shape[-1]+2)

    def test_sharded_export_preserves_inkling_and_training_processor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);base=root/'base';archive=root/'archive';target=root/'export'
            archive.mkdir();tower=archive/'vision_tower';tower.mkdir()
            decoder=RicursiveForCausalLM(RicursiveConfig(**self.text_config))
            decoder.config.eos_token_id=self.tokenizer.bos_token_id
            decoder.load_state_dict({k:v for k,v in self.model.state_dict().items() if k.startswith(('model.','lm_head.'))})
            decoder.save_pretrained(base,max_shard_size='5KB')
            save_file(self.model.projector.state_dict(),archive/'projector.safetensors')
            save_file(self.model.vision_tower.state_dict(),tower/'vision.safetensors')
            (tower/'config.json').write_text(json.dumps(self.vision))
            (archive/'vision_config.json').write_text(json.dumps({'vision_encoder_type':'inkling2','projector_hidden_size':64}))
            self.processor.save_pretrained(archive)
            (archive/'ARCHIVE_COMPLETE.json').write_text(json.dumps({'base_revision':'tiny-test','vision_revision':'tiny-test',
                'files':[{'path':'projector.safetensors','sha256':sha256(archive/'projector.safetensors')}]}))
            with redirect_stdout(io.StringIO()):info=export(base,archive,target)
            self.assertEqual(info['vision_encoder_type'],'inkling2')
            self.assertEqual(info['default_image_tokens'],1024)
            self.assertEqual(info['max_long_side'],1280)
            generation=json.loads((target/'generation_config.json').read_text())
            self.assertEqual(generation['eos_token_id'],self.tokenizer.eos_token_id)
            index=json.loads((target/'model.safetensors.index.json').read_text())
            self.assertEqual({r['name'] for r in info['shards']},set(index['weight_map'].values()))
            loaded=AutoModelForCausalLM.from_pretrained(target,trust_remote_code=True)
            for key,value in self.model.state_dict().items():
                torch.testing.assert_close(value,loaded.state_dict()[key],rtol=0,atol=0)
            image_processor=AutoProcessor.from_pretrained(target,trust_remote_code=True,use_fast=False).image_processor
            self.assertEqual(image_processor.patch_size,20)
            self.assertEqual(image_processor.padding_value,-1)
            self.assertEqual(image_processor.max_long_side,1280)


if __name__=='__main__':unittest.main(verbosity=2)
