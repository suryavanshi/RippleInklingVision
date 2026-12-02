"""Publication guards and consistent results in both READMEs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import publish_hf
from .results import update_readme


class PublicationTests(unittest.TestCase):
    def test_early_release_card_names_requested_repo_and_discloses_one_epoch(self):
        report={'initial_eval':{'initial_loss':1.23},'final_eval':{'final_loss':1.15}}
        docs={'8192 tokens / final answer':{'metrics':{'image':{
            'anls':14.6,'exact_match_correct':8,'samples':100,'hit_token_limit':1}}}}
        card=publish_hf.model_card(report,{'train_sources':{'DocVQA':12000}}, {},
            early_checkpoint=True,docvqa_reports=docs,initial_validation={'step':700,'validation_loss':1.234})
        self.assertIn('# RippleInklingVision-65B',card)
        self.assertIn('Very early checkpoint',card)
        self.assertIn('work in progress',card)
        self.assertIn('Performance is currently poor',card)
        self.assertIn('The model was trained for **1 epoch**.',card)
        self.assertNotIn("at the user's request",card)
        self.assertIn('**1.23**',card)
        self.assertIn('**1.15**',card)
        self.assertIn('repo = "suryavanshi/RippleInklingVision-65B"',card)
        self.assertIn('| 8192 tokens / final answer | image | 14.60 | 8/100 | 1 |',card)
        self.assertNotIn('{{',card)

    def test_early_publisher_also_requires_explicit_upload_gate(self):
        from . import publish_early_hf
        with patch('sys.argv',['publish_early_hf']),patch.dict('os.environ',{'RIPPLE_ALLOW_HF_UPLOAD':'0'}),patch.object(publish_early_hf,'HfApi') as api:
            with self.assertRaisesRegex(RuntimeError,'authorization gate'):publish_early_hf.main()
            api.assert_not_called()

    def test_public_visibility_cannot_change_without_both_release_gates(self):
        from . import release_early_hf
        with patch.dict('os.environ',{'RIPPLE_ALLOW_HF_UPLOAD':'1','RIPPLE_PUBLISH_AFTER_VERIFY':'0'}),patch.object(release_early_hf,'HfApi') as api:
            with self.assertRaisesRegex(RuntimeError,'public-release gates'):release_early_hf.release('/missing-proof.json')
            api.assert_not_called()

    def test_incomplete_training_cannot_touch_hub(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); run = root / 'run'; model = root / 'model'
            run.mkdir(); model.mkdir()
            (run / 'report.json').write_text(json.dumps({'passed': False}))
            (model / 'EXPORT_COMPLETE.json').write_text('{}')
            with patch('sys.argv', ['publish_hf', '--run', str(run), '--model', str(model),'--dry-run']), patch.object(publish_hf, 'HfApi') as api:
                with self.assertRaises(AssertionError): publish_hf.main()
                api.assert_not_called()

    def test_upload_hold_prevents_all_hub_calls(self):
        with patch('sys.argv',['publish_hf']), patch.dict('os.environ',{'RIPPLE_ALLOW_HF_UPLOAD':'0'}), patch.object(publish_hf,'HfApi') as api:
            with self.assertRaisesRegex(RuntimeError,'on hold'):publish_hf.main()
            api.assert_not_called()

    def test_model_card_contains_measured_scores_and_github_link(self):
        report = {'initial_eval': {'initial_loss': 2.5}, 'final_eval': {'final_loss': 1.25}}
        data = {'train_sources': {'DocVQA': 12000}}
        evaluations = {'budget1024': {'metrics': [{'dataset': 'POPE', 'condition': 'image',
            'correct': 1, 'samples': 2, 'restricted_choice_accuracy': .5}]}}
        card = publish_hf.model_card(report, data, evaluations)
        self.assertNotIn('{{', card)
        self.assertIn('https://github.com/suryavanshi/RippleInklingVision', card)
        self.assertIn('| budget1024 | POPE | image | 1/2 | 50.0% |', card)
        self.assertIn('| DocVQA | 12,000 |', card)

    def test_readme_update_preserves_surroundings_and_is_idempotent(self):
        report = {'initial_eval': {'initial_loss': 2.5}, 'final_eval': {'final_loss': 1.25}}
        evaluations = {'pixel448': {'metrics': [{'dataset': 'SyntheticPerception', 'condition': 'image',
            'correct': 1, 'samples': 4, 'restricted_choice_accuracy': .25}]}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); path = root / 'README.md'
            path.write_text('before\n<!-- EVAL_RESULTS_START -->pending<!-- EVAL_RESULTS_END -->\nafter')
            update_readme(root, report, evaluations)
            expected = path.read_text()
            update_readme(root, report, evaluations)
            self.assertEqual(path.read_text(), expected)
            self.assertTrue(expected.startswith('before\n'))
            self.assertTrue(expected.endswith('\nafter'))
            self.assertIn('1/4 | 25.0%', expected)


if __name__ == '__main__': unittest.main(verbosity=2)
