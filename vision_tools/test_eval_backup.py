"""Evaluation-only results must be backed up before their VM can terminate."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock,patch

from . import backup_lambda


class EvaluationBackupTests(unittest.TestCase):
    def test_eval_without_training_root_is_uploaded_and_keeps_training_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            evaluation=root/'work/evaluations/rippleinkling-docvqa100-epoch1-v1'
            evaluation.mkdir(parents=True)
            (evaluation/'report.json').write_text('{"samples":100}')
            home=root/'home';home.mkdir()
            (home/'ripple-lambda.log').write_text('evaluation completed')
            paths=MagicMock(side_effect=lambda value:root/str(value).lstrip('/'))
            paths.home.return_value=home
            batch=MagicMock();volume=MagicMock()
            volume.batch_upload.return_value.__enter__.return_value=batch
            modal=SimpleNamespace(Volume=SimpleNamespace(from_name=MagicMock(return_value=volume)))
            with patch.object(backup_lambda,'Path',paths),patch.dict('sys.modules',{'modal':modal}),redirect_stdout(io.StringIO()):
                backup_lambda.main()
            batch.put_directory.assert_called_once_with(evaluation,'/lambda-evaluations/'+evaluation.name)
            batch.put_file.assert_called_once_with(home/'ripple-lambda.log',
                '/lambda-evaluations/'+evaluation.name+'/pipeline.log')


if __name__=='__main__':unittest.main()
