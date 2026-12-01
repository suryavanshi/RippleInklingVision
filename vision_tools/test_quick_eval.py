"""Subset balance, checkpoint assembly parity and preserved component identity."""
from collections import Counter
import unittest

from PIL import Image
import torch
from hf_model.inkling import InklingProjector, InklingTower
from upstream.configuration_ricursive import RicursiveConfig
from upstream.modeling_ricursive import RicursiveForCausalLM
from .checkpoint_eval_model import assemble
from .quick_subset import sample_indices
from .model import RippleVision
from .inkling import processor
from .data import Collator, encode


class QuickEvalTests(unittest.TestCase):
    def test_subset_is_balanced_deterministic_and_preserves_full_indices(self):
        rows=[]
        for answer in ['yes','no']:
            rows.extend([{'dataset':'POPE','subject':'object_presence','answer':answer} for _ in range(64)])
        for subject in ['color','count','spatial','ocr']:
            for answer in 'ABCD':
                rows.extend([{'dataset':'SyntheticPerception','subject':subject,'answer':answer} for _ in range(6)])
        selected=sample_indices(rows,100)
        self.assertEqual(selected,sample_indices(rows,100))
        self.assertEqual(len(set(selected)),100)
        counts=Counter((rows[i]['dataset'],rows[i]['subject']) for i in selected)
        self.assertEqual(counts[('POPE','object_presence')],60)
        for subject in ['color','count','spatial','ocr']:self.assertEqual(counts[('SyntheticPerception',subject)],10)
        self.assertEqual(Counter(rows[i]['answer'] for i in selected if rows[i]['dataset']=='POPE'),{'yes':30,'no':30})
        self.assertEqual(sample_indices(rows,len(rows)),list(range(len(rows))))

    def test_meta_assembly_reuses_weights_and_preserves_logits(self):
        from .test_inkling import InklingTests
        InklingTests.setUpClass()
        fixture=InklingTests
        native=RippleVision(RicursiveForCausalLM(RicursiveConfig(**fixture.text_config)),
            InklingTower(fixture.vision),InklingProjector(32,64,32)).eval()
        model=assemble(native,fixture.tokenizer)
        self.assertIs(model.model,native.llm.model)
        self.assertIs(model.projector,native.projector)
        row=encode(fixture.tokenizer,'What color?','red',6)
        row.update(processor()(Image.new('RGB',(80,120),'red')))
        batch=Collator(fixture.tokenizer.pad_token_id)([row])
        with torch.no_grad():
            torch.testing.assert_close(model(**batch,loss_only=True).loss,native(**batch)['loss'],rtol=1e-6,atol=1e-6)
            inputs={key:value for key,value in batch.items() if key!='labels'}
            embeddings=native.embed(batch['input_ids'],batch['image_mask'],batch['pixel_values'],batch['grid_thws'])
            expected=native.llm(inputs_embeds=embeddings,attention_mask=batch['attention_mask'],
                                use_cache=False,logits_to_keep=1).logits
            actual=model(**inputs,use_cache=False,logits_to_keep=1).logits
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertTrue(all(not p.is_meta and not p.requires_grad for p in model.parameters()))


if __name__=='__main__':unittest.main(verbosity=2)
