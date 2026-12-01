"""CPU checks for preserving optimizer moments and schedules across migration."""
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch
from transformers import get_cosine_schedule_with_warmup
from hf_model.inkling import InklingProjector
from .sharded_inkling import optimizer_for, load_optimizer
from .training_common import validation_rounds


class ShardedResumeTests(unittest.TestCase):
    def test_value_seed_identity_edges_preserve_logits_and_input_gradients(self):
        from .test_hf import HuggingFaceTests
        from upstream.configuration_ricursive import RicursiveConfig
        from upstream.modeling_ricursive import RicursiveForCausalLM
        HuggingFaceTests.setUpClass()
        original=RicursiveForCausalLM(RicursiveConfig(**HuggingFaceTests.text_config)).eval().requires_grad_(False)
        isolated=deepcopy(original);isolated.model.fsdp_clone_value_residual=True
        inputs=torch.randn(1,8,32,requires_grad=True)
        other=inputs.detach().clone().requires_grad_(True)
        first=original(inputs_embeds=inputs,use_cache=False,logits_to_keep=1).logits
        second=isolated(inputs_embeds=other,use_cache=False,logits_to_keep=1).logits
        torch.testing.assert_close(first,second,rtol=0,atol=0)
        first.sum().backward();second.sum().backward()
        torch.testing.assert_close(inputs.grad,other.grad,rtol=1e-5,atol=1e-6)
        self.assertTrue(all(p.grad is None for p in isolated.parameters()))
    def test_uneven_validation_runs_equal_forwards_and_counts_each_row_once(self):
        for size in [100,128,1020]:
            schedules=[validation_rounds(size,8,rank) for rank in range(8)]
            self.assertEqual(len({len(rows) for rows in schedules}),1)
            counted=[index for rows in schedules for index,valid in rows if valid]
            self.assertEqual(sorted(counted),list(range(size)))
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
