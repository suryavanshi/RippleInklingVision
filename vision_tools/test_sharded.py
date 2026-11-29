"""CPU checks for preserving optimizer moments and schedules across migration."""
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import get_cosine_schedule_with_warmup
from hf_model.inkling import InklingProjector
from .sharded_inkling import optimizer_for, load_optimizer


class ShardedResumeTests(unittest.TestCase):
    def test_restores_adam_moments_and_learning_rate(self):
        torch.manual_seed(4)
        first = InklingProjector(8, 16, 12)
        optimizer = optimizer_for(first)
        scheduler = get_cosine_schedule_with_warmup(optimizer, 94, 3126)
        for _ in range(5):
            optimizer.zero_grad()
            first([torch.randn(3, 4, 8)])[0].square().mean().backward()
            optimizer.step(); scheduler.step()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'optimizer.pt'
            torch.save(optimizer.state_dict(), path)
            second = InklingProjector(8, 16, 12)
            second.load_state_dict(first.state_dict())
            restored = optimizer_for(second)
            load_optimizer(restored, path)
            resumed = get_cosine_schedule_with_warmup(restored, 94, 3126)
            resumed.load_state_dict(scheduler.state_dict())
            for group, rate in zip(restored.param_groups, resumed.get_last_lr()): group['lr'] = rate
            for old, new in zip(optimizer.param_groups, restored.param_groups):
                self.assertEqual(old['lr'], new['lr'])
                for a, b in zip(old['params'], new['params']):
                    for name in ['exp_avg', 'exp_avg_sq', 'step']:
                        torch.testing.assert_close(optimizer.state[a][name], restored.state[b][name], rtol=0, atol=0)
            sample = torch.randn(3, 4, 8)
            for module, opt, schedule in [(first, optimizer, scheduler), (second, restored, resumed)]:
                opt.zero_grad(); module([sample])[0].square().mean().backward(); opt.step(); schedule.step()
            for a, b in zip(first.parameters(), second.parameters()): torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_rejects_changed_optimizer_parameter_order(self):
        first = optimizer_for(InklingProjector(8, 16, 12))
        for group in first.param_groups:
            for parameter in group['params']:
                first.state[parameter] = {'step': torch.tensor(1.), 'exp_avg': torch.zeros_like(parameter),
                                          'exp_avg_sq': torch.ones_like(parameter)}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'optimizer.pt'; torch.save(first.state_dict(), path)
            with self.assertRaisesRegex(RuntimeError, 'shape/order'):
                load_optimizer(optimizer_for(InklingProjector(8, 24, 12)), path)


if __name__ == '__main__': unittest.main(verbosity=2)
