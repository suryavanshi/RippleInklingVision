"""Metric boundaries and cached multimodal answer generation without pretrained weights."""
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from .docvqa_metrics import score_answer,score_generation


class DocVQATests(unittest.TestCase):
    def test_final_answer_extraction_never_scores_reasoning_as_the_answer(self):
        result=score_generation('<think>Maybe cat, but no.</think>\nFinal answer: dog',['dog'])
        self.assertEqual(result['final_answer'],'dog')
        self.assertEqual(result['anls'],1.)
        self.assertEqual(result['raw_anls'],0.)
        self.assertFalse(result['final_answer_missing'])
        result=score_generation('<think>The word is cat, but I am still thinking',['cat'])
        self.assertIsNone(result['final_answer'])
        self.assertTrue(result['final_answer_missing'])
        self.assertEqual(result['anls'],0.)
        self.assertEqual(score_generation('<think>cat</think>\nAnswer: dog',['cat'])['anls'],0.)
        self.assertEqual(score_generation('  1998 ',['1998'])['anls'],1.)

    def test_anls_threshold_multiple_references_and_normalization(self):
        self.assertEqual(score_answer('  NEW\nYork ',['new york']),{'anls':1.,'exact_match':True})
        self.assertEqual(score_answer('cats',['cat'])['anls'],.75)
        self.assertEqual(score_answer('ab',['ac'])['anls'],0.)
        self.assertEqual(score_answer('cats',['dog','cats'])['anls'],1.)
        self.assertEqual(score_answer('',['cat'])['anls'],0.)
        self.assertFalse(score_answer('1,000',['1000'])['exact_match'])
        with self.assertRaises(ValueError):score_answer('cat',[])

    def test_images_inserted_only_at_prefill_and_batched_answers_match_single(self):
        from hf_model.configuration_ripple_vision import RippleVisionConfig
        from hf_model.modeling_ripple_vision import RippleVisionForConditionalGeneration
        from hf_model.processing_ripple_vision import RippleVisionProcessor
        from .test_inkling import InklingTests
        from .inkling import processor
        from .evaluate_docvqa import generate_answers
        InklingTests.setUpClass()
        torch.manual_seed(42)
        model=RippleVisionForConditionalGeneration(RippleVisionConfig(
            vision_config=InklingTests.vision,vision_encoder_type='inkling2',projector_hidden_size=64,
            **InklingTests.text_config)).eval()
        proc=RippleVisionProcessor(processor(),InklingTests.tokenizer)
        questions=['What color?','What is 2 + 2?']
        images=[Image.new('RGB',(80,120),'red'),Image.new('RGB',(120,80),'blue')]
        with torch.inference_mode(),patch.object(model,'image_embeddings',wraps=model.image_embeddings) as inserted:
            together=generate_answers(model,proc,questions,images,8)
            self.assertEqual(inserted.call_count,1)
            separately=[generate_answers(model,proc,[q],[im],8)[0] for q,im in zip(questions,images)]
        self.assertEqual([x['generated_token_ids'] for x in together],
                         [x['generated_token_ids'] for x in separately])
        self.assertTrue(all(x['image_tokens']==6 for x in together))
        with torch.inference_mode():text=generate_answers(model,proc,questions,[None,None],8)
        self.assertTrue(all(x['image_tokens']==0 for x in text))
        heartbeats=[]
        with torch.inference_mode():
            observed=generate_answers(model,proc,questions,images,8,heartbeats.append)
        self.assertEqual([x['generated_token_ids'] for x in observed],
                         [x['generated_token_ids'] for x in together])
        self.assertTrue(heartbeats)
        with patch.object(model,'generate',side_effect=lambda **kw:torch.cat([
            kw['input_ids'],torch.full((2,1),proc.tokenizer.eos_token_id,dtype=torch.long)],dim=1)) as generated:
            large=generate_answers(model,proc,questions,images,8192)
        self.assertEqual(generated.call_args.kwargs['max_new_tokens'],8192)
        self.assertTrue(all(not x['hit_token_limit'] for x in large))


if __name__=='__main__':unittest.main(verbosity=2)
