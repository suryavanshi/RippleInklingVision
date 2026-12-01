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
from .training_common import fingerprint, text_probe, LengthAwareDataset, validation_rounds

RUN = Path('/work/runs/sft-inkling2-lambda-100k-1024-v1')


def scalar_mean(value, device):
    item = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(item)
    return item.item() / dist.get_world_size()


@torch.no_grad()
def evaluate(model, dataset, collator, device):
    # Every rank executes exactly the same number of FSDP forwards.
    world = dist.get_world_size()
    indices = validation_rounds(len(dataset),world,dist.get_rank())
    model.eval()
    total = 0.
    for index,valid in indices:
        # Pad the forward schedule, but never count duplicated dummy examples.
        batch = {key: value.to(device) for key, value in collator([dataset[index]]).items()}
        with torch.autocast('cuda', dtype=torch.bfloat16): loss=model(**batch)['loss'].item()
        if valid:total+=loss
    return scalar_mean(total,device)*world/len(dataset)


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
    parser.add_argument('--probe-every',type=int,default=100)
    parser.add_argument('--grounding-every',type=int,default=300)
    parser.add_argument('--stop-after-epoch',type=int,choices=[1,2],default=2,
                        help='Stop at this epoch boundary without changing the original LR schedule')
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
        gpu=torch.cuda.get_device_name(rank),code_sha256=sha256(__file__),
        model_source_sha256=sha256(Path('/opt/ripple/upstream/modeling_ricursive.py')),
        sharding_source_sha256=sha256(Path(__file__).with_name('sharded_inkling.py')),
        training_configuration={'checkpointing':True,'microbatch_size':args.microbatch,
            'gradient_accumulation_steps':accumulation,'world_size':world,'global_batch':64,'mlp_chunk':1024},
        resume_note='Projector, Adam moments, scheduler and global step restored. GPU count/sample ordering and RNG change across providers.')
    if (RUN/'sharded-profile.json').exists():metadata['profile']=json.loads((RUN/'sharded-profile.json').read_text())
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
    epoch_steps = math.ceil(len(train) / 64)
    assert epoch_steps * 2 == 3126
    target_step = epoch_steps * args.stop_after_epoch
    assert state['global_step'] < target_step, 'Checkpoint has already reached the requested epoch boundary'
    metadata['requested_stop_epoch'] = args.stop_after_epoch
    metadata['requested_stop_step'] = target_step
    if rank == 0:
        (RUN / 'run_config.json').write_text(json.dumps(metadata, indent=2))
    initial_loss = evaluate(model, validation, collator, device)
    from collections import defaultdict
    buckets=defaultdict(list)
    for index,row in enumerate(validation.rows):buckets[row['source']].append(index)
    probe_indices=[]
    for offset in range(max(map(len,buckets.values()))):
        for source in sorted(buckets):
            if offset<len(buckets[source]):probe_indices.append(buckets[source][offset])
        if len(probe_indices)>=128:break
    validation_probe=Subset(validation,probe_indices[:128])
    initial_probe=evaluate(model,validation_probe,collator,device)
    from .distributed_grounding import evaluate as grounding_probe
    grounding_probe(model,projector,tokenizer,processor,device,RUN,state['global_step'])
    if rank==0:
        validation_record={'step':state['global_step'],'validation_loss':initial_loss,
                           'probe_loss':initial_probe,'probe_indices':probe_indices[:128]}
        (RUN/f'resume_validation_step-{state["global_step"]}.json').write_text(json.dumps(validation_record,indent=2))
        if not (RUN/'initial_validation.json').exists():
            (RUN/'initial_validation.json').write_text(json.dumps(validation_record,indent=2))
        print(json.dumps({'resumed_step':state['global_step'],'initial_validation_loss':initial_loss,
                         'initial_probe_loss':initial_probe}),flush=True)
    text_before = text_probe(model, tokenizer, device)
    step = state['global_step']; initial_step = step; started = time.time()
    last_loss = None
    for epoch in range(step // epoch_steps, args.stop_after_epoch):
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
                    'requested_stop_step':target_step,'requested_stop_epoch':args.stop_after_epoch,
                    'loss': last_loss, 'grad_norm': norm, 'learning_rate': scheduler.get_last_lr()[0],
                    'samples_per_second': (step - initial_step) * 64 / elapsed,
                    'estimated_remaining_seconds': (target_step - step) * elapsed / (step - initial_step)}
                if rank == 0:
                    (RUN / 'progress.json').write_text(json.dumps(progress, indent=2))
                    with (RUN / 'metrics.jsonl').open('a') as handle: handle.write(json.dumps(progress) + '\n')
                    print(json.dumps(progress), flush=True)
            if step % 100 == 0 or step == target_step:
                save_checkpoint(RUN, step, position, model, projector, optimizer, scheduler, tokenizer, processor, metadata)
                if rank==0:
                    try:
                        from .backup_lambda import main as backup
                        backup()
                    except Exception as error:
                        (RUN/'backup-warning.json').write_text(json.dumps({'step':step,'error':str(error)}))
                        print(json.dumps({'backup_warning':str(error),'step':step}),flush=True)
                dist.barrier()
            if args.probe_every and step%args.probe_every==0:
                probe_loss=evaluate(model,validation_probe,collator,device)
                if rank==0:
                    value={'step':step,'probe_loss':probe_loss,'initial_probe_loss':initial_probe,'samples':len(validation_probe)}
                    with (RUN/'validation_probe.jsonl').open('a') as handle:handle.write(json.dumps(value)+'\n')
                    print(json.dumps({'validation_probe':value}),flush=True)
                model.train()
            if (args.grounding_every and step%args.grounding_every==0) or step==target_step:
                grounding_probe(model,projector,tokenizer,processor,device,RUN,step)
                model.train()
        epoch_loss = evaluate(model, validation, collator, device)
        if rank == 0: print(json.dumps({'epoch': epoch + 1, 'validation_loss': epoch_loss}), flush=True)
    assert step == target_step
    final_loss = epoch_loss
    text_after = text_probe(model, tokenizer, device)
    frozen_after = (fingerprint(model.llm), fingerprint(model.vision))
    passed = frozen_after == frozen_before and fingerprint(projector) != projector_before
    passed = passed and torch.equal(text_before, text_after) and math.isfinite(final_loss)
    assert scalar_mean(float(passed), device) == 1., 'Frozen tower or text probe changed'
    if rank == 0:
        shutil.copytree(RUN / f'checkpoint-{target_step}', RUN / 'final')
        shutil.copyfile(RUN / f'checkpoint-{target_step}/trainer_state.json', RUN / 'trainer_state.json')
        report = {'passed': True, 'vision_encoder': 'inkling2', 'samples': 100000,
            'trainable_parameters': 44838656, 'metadata': metadata, 'world_size': world,
            'gpu': torch.cuda.get_device_name(), 'initial_eval': {'initial_loss': initial_loss},
            'final_eval': {'final_loss': final_loss},
            'train_metrics': {'epoch': float(args.stop_after_epoch), 'global_step': step},
            'original_schedule_complete':step==3126,'requested_epochs_complete':True,
            'requested_stop_epoch':args.stop_after_epoch,'original_planned_steps':3126,
            'training_seconds': time.time() - started, 'text_probe_max_abs_difference': 0.,
            'frozen_parameter_sentinels_unchanged': True, 'projector_changed': True,
            'gradient_audit': json.loads((RUN / 'gradient_audit.json').read_text()),
            'note': 'Mechanics audit; separate grounding checks measure visual accuracy.'}
        (RUN / 'report.json').write_text(json.dumps(report, indent=2))
        (RUN / 'progress.json').write_text(json.dumps({'status': 'completed_requested_epochs',
            'step': step, 'max_steps': 3126,'epoch':float(args.stop_after_epoch),
            'requested_stop_step':target_step,'original_schedule_complete':step==3126,
            'validation_loss':final_loss}))
    dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__': main()
