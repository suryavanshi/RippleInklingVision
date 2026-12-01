"""Safety checks for accepting only complete matching cutover checkpoints."""
import json
from pathlib import Path
import tempfile
import unittest

from .limit_epoch import checkpoint_ready


class EpochLimitTests(unittest.TestCase):
    def test_checkpoint_must_be_complete_and_match_the_original_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(checkpoint_ready(root, 1500))
            for name in ['projector.safetensors', 'optimizer.pt', 'scheduler.pt',
                         'vision_config.json', 'tokenizer_config.json', 'preprocessor_config.json']:
                (root / name).touch()
            state = root / 'trainer_state.json'
            state.write_text(json.dumps({'global_step':1400,'max_steps':3126}))
            self.assertFalse(checkpoint_ready(root, 1500))
            state.write_text(json.dumps({'global_step':1500,'max_steps':1563}))
            self.assertFalse(checkpoint_ready(root, 1500))
            state.write_text(json.dumps({'global_step':1500,'max_steps':3126}))
            self.assertTrue(checkpoint_ready(root, 1500))
            (root / 'optimizer.pt').unlink()
            self.assertFalse(checkpoint_ready(root, 1500))


if __name__ == '__main__':
    unittest.main()
