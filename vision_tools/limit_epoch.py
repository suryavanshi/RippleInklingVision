"""Replace a fixed two-epoch worker at a saved checkpoint without its exit trap.

Run on the Lambda node only. The replacement pipeline owns backup and shutdown.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import time

RUN = Path('/work/runs/sft-inkling2-lambda-100k-1024-v1')


def command(pid):
    try:
        return Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    except (FileNotFoundError, ProcessLookupError):
        return ''


def descendants(pid):
    parents = {}
    for item in Path('/proc').iterdir():
        if not item.name.isdigit():
            continue
        try:
            status = (item / 'status').read_text()
            parents[int(item.name)] = int(next(line.split()[1] for line in status.splitlines()
                                              if line.startswith('PPid:')))
        except (FileNotFoundError, ProcessLookupError):
            pass
    result = {pid}
    while True:
        added = {child for child, parent in parents.items() if parent in result} - result
        if not added:
            return result
        result.update(added)


def checkpoint_ready(path, step):
    required = ['projector.safetensors', 'optimizer.pt', 'scheduler.pt', 'trainer_state.json',
                'vision_config.json', 'tokenizer_config.json', 'preprocessor_config.json']
    if not all((path / name).is_file() for name in required):
        return False
    state = json.loads((path / 'trainer_state.json').read_text())
    return state['global_step'] == step and state['max_steps'] == 3126


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wrapper-pid', type=int, required=True)
    parser.add_argument('--timeout-pid', type=int, required=True)
    parser.add_argument('--checkpoint-step', type=int, default=1500)
    args = parser.parse_args()
    assert 0 < args.checkpoint_step < 1563
    assert 'bash lambda/run.sh' in command(args.wrapper_pid)
    assert 'timeout --signal=TERM' in command(args.timeout_pid)
    assert 'vision_tools.train_inkling_sharded' in command(args.timeout_pid)
    checkpoint = RUN / f'checkpoint-{args.checkpoint_step}'
    deadline = time.monotonic() + 2 * 3600
    record = {'requested_stop_epoch': 1, 'requested_stop_step': 1563,
              'cutover_checkpoint': str(checkpoint), 'status': 'waiting_for_checkpoint',
              'original_wrapper_pid': args.wrapper_pid, 'original_timeout_pid': args.timeout_pid}
    marker = RUN / 'one_epoch_control.json'
    marker.write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)
    while not checkpoint_ready(checkpoint, args.checkpoint_step):
        if time.monotonic() > deadline or not command(args.timeout_pid):
            raise RuntimeError('Original worker ended or checkpoint wait timed out; no process changed')
        time.sleep(5)
    assert 'bash lambda/run.sh' in command(args.wrapper_pid)
    assert os.getpgid(args.timeout_pid) == args.timeout_pid
    workers = descendants(args.timeout_pid)
    # SIGKILL prevents the obsolete wrapper's EXIT trap from terminating the VM.
    # Its replacement performs backup and shutdown after the requested evaluation.
    os.kill(args.wrapper_pid, signal.SIGKILL)
    os.killpg(args.timeout_pid, signal.SIGTERM)
    deadline = time.monotonic() + 90
    while any(command(pid) for pid in workers) and time.monotonic() < deadline:
        time.sleep(1)
    for pid in workers:
        if command(pid):
            os.kill(pid, signal.SIGKILL)
    assert checkpoint_ready(checkpoint, args.checkpoint_step)
    record.update(status='ready_to_resume_one_epoch', cutover_time_unix=time.time())
    marker.write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
