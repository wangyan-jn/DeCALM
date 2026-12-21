"""Check files, plan twice from the checkpoint, and verify all actions and outcomes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from evaluate import ROOT, SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('cube', 'drawer', 'faucet'), required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, help='Default: all three seeds.')
    parser.add_argument('--output', type=Path, required=True, help='New directory for both runs.')
    parser.add_argument('--gpus', default='0', help='Comma-separated physical CUDA/EGL device IDs.')
    parser.add_argument('--workers-per-gpu', type=int, choices=(1, 2), default=1,
                        help='Two concurrent groups per GPU can speed up Meta-World evaluation.')
    args = parser.parse_args()
    devices = args.gpus.split(',')
    if not all(d.isdecimal() for d in devices) or len(set(devices)) != len(devices):
        parser.error('Supply distinct nonnegative GPU indices.')
    common = ['--dataset', args.dataset]
    if args.seed is not None:
        common += ['--seed', str(args.seed)]
    if args.output.exists():
        parser.error('Use a fresh output directory to prevent reuse of old traces.')
    python = sys.executable
    subprocess.run([python, str(ROOT / 'check_inputs.py'), '--dataset', args.dataset,
                    '--weights'], check=True)
    workers = (3 if args.seed is None else 1) if args.dataset == 'cube' else 8
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)

    def worker(i):
        gpu = devices[i % len(devices)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu,
                   PYOPENGL_PLATFORM='egl', MUJOCO_GL='egl', HF_HUB_OFFLINE='1',
                   PYTHONNOUSERSITE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        for target in ('a', 'b'):
            logfile = out / f'{target}-{i}.log'
            print(f'{args.dataset} worker {i + 1}/{workers} on GPU {gpu}, pass {target}: {logfile.name}',
                  flush=True)
            cmd = [python, '-u', str(ROOT / 'evaluate.py'), *common, '--output', str(out / target),
                   '--shards', str(workers), '--shard', str(i)]
            with logfile.open('x') as log:
                run = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            if run.returncode:
                raise RuntimeError(f'Worker failed. See {logfile.name}')

    # A lane runs only complete groups. Each group uses the same device for both passes.
    lanes = min(workers, len(devices) * args.workers_per_gpu)
    def on_lane(j):
        for i in range(j, workers, lanes):
            worker(i)
    with ThreadPoolExecutor(max_workers=lanes) as executor:
        list(executor.map(on_lane, range(lanes)))
    subprocess.run([python, str(ROOT / 'verify_replay.py'), str(out / 'a'), str(out / 'b'),
                    *common, '--reference', 'release', '--json', str(out / 'verified.json')],
                   check=True)


if __name__ == '__main__':
    main()
