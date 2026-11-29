"""Behavioral checks for the new source filters and batching geometry."""
import unittest
import io
import tempfile
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import TrainingArguments

from hf_model.image_processing_ripple_vision import RippleVisionImageProcessor
from .diverse_recipe import DOCVQA, FINEVISION, RATING_KEYS, RECIPE, rating_eligible, split_files
from .prepare_diverse import candidate_rows, raw_pairs, restore_partial
from .prepare import ImageStoreWriter
from .reference_protocol import sha256
import json
import pyarrow as pa
from .training_common import image_token_count


class DiverseTests(unittest.TestCase):
    def test_individual_turn_quality_and_missing_ratings(self):
        row={key:[5,2] for key in RATING_KEYS}
        row['texts']=[{'user':'What color is the object?','assistant':'Red.'},
                      {'user':'What is the capital of France?','assistant':'Paris.'}]
        self.assertTrue(rating_eligible(row,0))
        self.assertFalse(rating_eligible(row,1))
        self.assertEqual(len(raw_pairs(row,FINEVISION,Counter())),1)
        row.pop('visual_dependency_ratings')
        self.assertFalse(rating_eligible(row,0))

    def test_human_answer_selection_and_empty_rejection(self):
        pairs=raw_pairs({'question':'What year?','answers':['2024','2024.']},DOCVQA,Counter())
        self.assertEqual(pairs[0][1],'2024')
        self.assertIn('What year?',pairs[0][0])
        self.assertEqual(raw_pairs({'question':'What year?','answers':[]},DOCVQA,Counter()),[])

    def test_only_explicit_source_train_files(self):
        names=['DocVQA/train-00000.parquet','DocVQA/validation-00000.parquet',
               'DocVQA/test-00000.parquet','InfographicVQA/train-00000.parquet']
        info=SimpleNamespace(siblings=[SimpleNamespace(rfilename=name) for name in names])
        self.assertEqual(split_files(info,'DocVQA'),names[:1])

    def test_sequence_lengths_match_real_processor(self):
        processor=RippleVisionImageProcessor()
        for size in [(512,512),(896,896),(1200,1800),(2400,300),(31,900),(8,19),(1025,900),(3600,5200)]:
            actual=int(processor(Image.new('RGB',size))['grid_thws'].prod().item()//4)
            self.assertEqual(image_token_count(*size),actual)
            self.assertLessEqual(actual,1024)

    def test_recipe_is_capped_and_totals_100k(self):
        self.assertEqual(sum(quota for *_,quota in RECIPE),100000)
        self.assertEqual(len(RECIPE),17)
        self.assertEqual(len({source for _,source,_,_ in RECIPE}),17)
        self.assertTrue(all(quota<=12000 for *_,quota in RECIPE))

    def test_parallel_decode_preserves_order_and_repeated_image_hashes(self):
        payloads=[]
        for color in ['red','blue']:
            buffer=io.BytesIO();Image.new('RGB',(37,53),color).save(buffer,format='PNG')
            payloads.append(buffer.getvalue())
        rows=[({'question':f'Question {i}?','answers':[str(i)],'image':{'bytes':payloads[i%2]}},
               'DocVQA/train-00000.parquet') for i in range(130)]
        tokenizer=SimpleNamespace(encode=lambda text,**kwargs:text.split())
        with patch('vision_tools.prepare_diverse.source_rows',return_value=iter(rows)):
            decoded=list(candidate_rows(DOCVQA,'DocVQA',None,tokenizer,Counter()))
        self.assertEqual([row[-1] for row in decoded],list(range(1,131)))
        self.assertEqual(len({row[2] for row in decoded}),2)
        self.assertTrue(all(row[3:5]==(37,53) for row in decoded))


if __name__=='__main__': unittest.main(verbosity=2)
