"""Native Torch training: frozen decoder FSDP + replicated projector DDP."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import shutil
import time

from PIL import Image
from safetensors.torch import save_file
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup, set_seed
from transformers.trainer_pt_utils import LengthGroupedSampler

from .data import Collator, encode
from .diverse_recipe import ROOT, REVISIONS
from .reference_protocol import sha256
from .sharded_inkling import load, load_optimizer, optimizer_for
from .training_common import fingerprint, text_probe, LengthAwareDataset

RUN = Path('/work/runs/sft-inkling2-lambda-100k-1024-v1')


def scalar_mean(value, device):
    item = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(item)
    return item.item() / dist.get_world_size()


@torch.no_grad()
def evaluate(model, dataset, collator, device):
    # Every rank executes exactly the same number of FSDP forwards.
    world = dist.get_world_size()
    assert len(dataset) % world == 0
    indices = range(dist.get_rank(), len(dataset), world)
    model.eval()
    total = 0.
    for index in indices:
        batch = {key: value.to(device) for key, value in collator([dataset[index]]).items()}
        with torch.autocast('cuda', dtype=torch.bfloat16): total += model(**batch)['loss'].item()
    return scalar_mean(total / len(indices), device)


def save_checkpoint(root, step, epoch, model, projector, optimizer, scheduler, tokenizer, processor, metadata):
    target = root / f'checkpoint-{step}'
    if dist.get_rank() == 0:
        temporary = target.with_name(target.name + '.partial')
        temporary.mkdir(parents=True, exist_ok=True)
        save_file({key: value.detach().cpu().contiguous() for key, value in projector.state_dict().items()},
                  str(temporary / 'projector.safetensors'))
        torch.save(optimizer.state_dict(), temporary / 'optimizer.pt')
        torch.save(scheduler.state_dict(), temporary / 'scheduler.pt')
        tokenizer.save_pretrained(temporary); processor.save_pretrained(temporary)
        (temporary / 'vision_config.json').write_text(json.dumps(metadata, indent=2))
        (temporary / 'trainer_state.json').write_text(json.dumps({
            'global_step': step, 'max_steps': 3126, 'epoch': epoch,
            'train_batch_size': metadata['microbatch_size'], 'global_batch': 64,
            'runtime': 'native_torch_fsdp_frozen_decoder_ddp_projector'}, indent=2))
        if target.exists(): raise RuntimeError(f'Refusing to overwrite completed checkpoint {target}')
        temporary.replace(target)
        previous = sorted(root.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1])
                          if p.name.split('-')[-1].isdigit() else -1)
        for old in previous[:-2]:
            if old.name.split('-')[-1].isdigit(): shutil.rmtree(old)
    dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--resume', required=True)
    parser.add_argument('--microbatch', type=int, default=1)
    parser.add_argument('--profile-only', action='store_true')
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK']); world = int(os.environ['WORLD_SIZE'])
    assert world in [2, 4, 8] and 64 % (world * args.microbatch) == 0
    torch.cuda.set_device(rank); torch.set_num_threads(1)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    device = torch.device('cuda', rank)
    set_seed(42)
    os.environ['RIPPLE_MLP_CHUNK'] = '1024'
    checkpoint = Path(args.resume)
    # A resumed Lambda run takes precedence over the migrated Modal checkpoint.
    available = [path for path in RUN.glob('checkpoint-*') if path.name.split('-')[-1].isdigit()
                 and (path / 'trainer_state.json').exists()
                 and (path / 'optimizer.pt').exists() and (path / 'scheduler.pt').exists()]
    if available: checkpoint = max(available, key=lambda path: int(path.name.split('-')[-1]))
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    assert state['max_steps'] == 3126 and state['global_step'] <= 3126
    metadata = json.loads((checkpoint / 'vision_config.json').read_text())
    assert metadata['vision_encoder_type'] == 'inkling2'
    manifest = json.loads((Path(ROOT) / 'manifest.json').read_text())
    assert manifest['samples'] == 100000 and manifest['revisions'] == REVISIONS
    assert metadata['data']['sha256'] == manifest['sha256']
    for name in ['train.jsonl', 'validation.jsonl']:
        assert sha256(Path(ROOT) / name) == manifest['sha256'][name]
    model, projector, processor = load(args.model, device, checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = '<|im_end|>'
    collator = Collator(tokenizer.pad_token_id)
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / 'report.json').exists(): raise RuntimeError('Lambda training already completed')
    optimizer = optimizer_for(projector)
    load_optimizer(optimizer, checkpoint / 'optimizer.pt')
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=94, num_training_steps=3126)
    scheduler.load_state_dict(torch.load(checkpoint / 'scheduler.pt', map_location='cpu', weights_only=True))
    # The scheduler constructor initializes LR at step zero; restore checkpoint LR.
    for group, learning_rate in zip(optimizer.param_groups, scheduler.get_last_lr()): group['lr'] = learning_rate
    optimizer.zero_grad(set_to_none=True)
    assert all(not p.requires_grad for p in model.llm.parameters())
    assert all(not p.requires_grad for p in model.vision.parameters())
    frozen_before = (fingerprint(model.llm), fingerprint(model.vision))
    projector_before = fingerprint(projector)
    accumulation = 64 // (world * args.microbatch)
    metadata.update(storage_provider='lambda', runtime={'torch': torch.__version__, 'cuda': torch.version.cuda},
        sharding='FSDP frozen decoder blocks; ignored replicated embeddings; DDP projector',
        microbatch_size=args.microbatch, world_size=world, resumed_from=str(checkpoint),
        resume_note='Projector, Adam moments, scheduler and global step restored. GPU count/sample ordering and RNG change across providers.')
    if rank == 0:
        (RUN / 'run_config.json').write_text(json.dumps(metadata, indent=2))
        (RUN / 'batch_contract.json').write_text(json.dumps({'global_batch': 64, 'max_steps': 3126,
            'world_size': world, 'per_device_batch_size': args.microbatch,
            'gradient_accumulation_steps': accumulation, 'resumed_global_step': state['global_step']}, indent=2))
    if args.profile_only:
        row = encode(tokenizer, 'Read the document and answer the question. ' * 32,
                     'The answer is forty two. ' * 12, 1024)
        row.update(processor(Image.new('RGB', (1280, 1280), 'white')))
        batch = {key: value.to(device) for key, value in collator([row] * args.microbatch).items()}
        model.train(); times = []
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            dist.barrier(); torch.cuda.synchronize(); started = time.perf_counter()
            with torch.autocast('cuda', dtype=torch.bfloat16): loss = model(**batch)['loss']
            loss.backward()
            torch.cuda.synchronize(); times.append(time.perf_counter() - started)
        norm = torch.nn.utils.clip_grad_norm_(projector.parameters(), float('inf')).item()
        assert math.isfinite(loss.item()) and 0 < norm < float('inf')
        assert all(p.grad is None for p in model.llm.parameters())
        assert all(p.grad is None for p in model.vision.parameters())
        assert (fingerprint(model.llm), fingerprint(model.vision)) == frozen_before
        peak = torch.cuda.max_memory_allocated() / 2**30
        assert peak < torch.cuda.get_device_properties(rank).total_memory / 2**30 * .90
        profile = {'passed': True, 'gpu': torch.cuda.get_device_name(), 'world_size': world,
            'microbatch_size': args.microbatch, 'loss': scalar_mean(loss.item(), device),
            'projector_grad_norm': norm, 'peak_gpu_gib': scalar_mean(peak, device),
            'samples_per_second': world * args.microbatch / scalar_mean(sum(times[1:]) / 2, device),
            'note': 'Full-budget synthetic forward/backward; no optimizer update; frozen towers unchanged.'}
        if rank == 0:
            (RUN / 'sharded-profile.json').write_text(json.dumps(profile, indent=2)); print(json.dumps(profile), flush=True)
        dist.destroy_process_group(); return
    train = LengthAwareDataset(Path(ROOT) / 'train.jsonl', tokenizer, processor, 1024)
    validation = LengthAwareDataset(Path(ROOT) / 'validation.jsonl', tokenizer, processor, 1024)
    initial_loss = evaluate(model, validation, collator, device)
    text_before = text_probe(model, tokenizer, device)
    step = state['global_step']; initial_step = step; started = time.time()
    epoch_steps = math.ceil(len(train) / 64)
    assert epoch_steps * 2 == 3126
    last_loss = None
    for epoch in range(step // epoch_steps, 2):
        completed = step - epoch * epoch_steps
        order = list(LengthGroupedSampler(batch_size=64, lengths=train.lengths,
                    generator=torch.Generator().manual_seed(42 + epoch)))
        local_order = order[rank::world]
        consumed = min(completed * 64, len(train)) // world
        loader = DataLoader(Subset(train, local_order[consumed:]), batch_size=args.microbatch,
            collate_fn=collator, num_workers=2, pin_memory=True, persistent_workers=True)
        iterator = iter(loader); remaining = len(loader)
        model.train()
        while remaining:
            count = min(accumulation, remaining); optimizer.zero_grad(set_to_none=True)
            total_loss = 0.
            for micro in range(count):
                batch = {key: value.to(device, non_blocking=True) for key, value in next(iterator).items()}
                context = model.projector.no_sync() if micro + 1 < count else nullcontext()
                with context:
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        loss = model(**batch)['loss']
                        total_loss += loss.detach().item()
                        loss = loss / count
                    loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.).item()
            assert 0 < norm < float('inf') and math.isfinite(total_loss)
            if step == initial_step:
                assert all(p.grad is None for p in model.llm.parameters())
                assert all(p.grad is None for p in model.vision.parameters())
                if rank == 0: (RUN / 'gradient_audit.json').write_text(json.dumps(
                    {'projector_grad_norm': norm, 'llm_frozen': True, 'vision_frozen': True}, indent=2))
            optimizer.step(); scheduler.step(); step += 1; remaining -= count
            position = epoch + (len(local_order) - remaining * args.microbatch) / len(local_order)
            if step % 10 == 0:
                last_loss = scalar_mean(total_loss / count, device)
                elapsed = time.time() - started
                progress = {'status': 'training', 'step': step, 'max_steps': 3126, 'epoch': position,
                    'loss': last_loss, 'grad_norm': norm, 'learning_rate': scheduler.get_last_lr()[0],
                    'samples_per_second': (step - initial_step) * 64 / elapsed,
                    'estimated_remaining_seconds': (3126 - step) * elapsed / (step - initial_step)}
                if rank == 0:
                    (RUN / 'progress.json').write_text(json.dumps(progress, indent=2))
                    with (RUN / 'metrics.jsonl').open('a') as handle: handle.write(json.dumps(progress) + '\n')
                    print(json.dumps(progress), flush=True)
            if step % 100 == 0 or step == 3126:
                save_checkpoint(RUN, step, position, model, projector, optimizer, scheduler, tokenizer, processor, metadata)
        epoch_loss = evaluate(model, validation, collator, device)
        if rank == 0: print(json.dumps({'epoch': epoch + 1, 'validation_loss': epoch_loss}), flush=True)
    assert step == 3126
    final_loss = epoch_loss
    text_after = text_probe(model, tokenizer, device)
    frozen_after = (fingerprint(model.llm), fingerprint(model.vision))
    passed = frozen_after == frozen_before and fingerprint(projector) != projector_before
    passed = passed and torch.equal(text_before, text_after) and math.isfinite(final_loss)
    assert scalar_mean(float(passed), device) == 1., 'Frozen tower or text probe changed'
    if rank == 0:
        shutil.copytree(RUN / 'checkpoint-3126', RUN / 'final')
        shutil.copyfile(RUN / 'checkpoint-3126/trainer_state.json', RUN / 'trainer_state.json')
        report = {'passed': True, 'vision_encoder': 'inkling2', 'samples': 100000,
            'trainable_parameters': 44838656, 'metadata': metadata, 'world_size': world,
            'gpu': torch.cuda.get_device_name(), 'initial_eval': {'initial_loss': initial_loss},
            'final_eval': {'final_loss': final_loss}, 'train_metrics': {'epoch': 2., 'global_step': step},
            'training_seconds': time.time() - started, 'text_probe_max_abs_difference': 0.,
            'frozen_parameter_sentinels_unchanged': True, 'projector_changed': True,
            'gradient_audit': json.loads((RUN / 'gradient_audit.json').read_text()),
            'note': 'Mechanics audit; separate grounding checks measure visual accuracy.'}
        (RUN / 'report.json').write_text(json.dumps(report, indent=2))
        (RUN / 'progress.json').write_text(json.dumps({'status': 'completed', 'step': step, 'max_steps': 3126}))
    dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__': main()
