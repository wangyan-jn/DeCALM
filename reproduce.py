"""Run planning once per seed and report success rates across all workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from evaluate import ROOT, SEEDS


def report_success(out, task, seeds):
    import numpy as np

    count = 50 if task == 'cube' else 64
    total = successes = 0
    for seed in seeds:
        hits = 0
        for i in range(count):
            with np.load(out / task / f'{seed}-{i:03d}.npz', allow_pickle=False) as case:
                hits += int(case['success'].item())
        print(f'{task} seed {seed}: {hits}/{count} ({100*hits/count:.2f}%)')
        successes += hits
        total += count
    print(f'{task}: {successes}/{total} ({100*successes/total:.2f}%)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('cube', 'drawer', 'faucet'), required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, help='Default: all three seeds.')
    parser.add_argument('--output', type=Path, required=True, help='New directory for this run.')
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
    workers = (3 if args.seed is None else 1) if args.dataset == 'cube' else 8
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)

    def worker(i):
        gpu = devices[i % len(devices)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu,
                   PYOPENGL_PLATFORM='egl', MUJOCO_GL='egl', HF_HUB_OFFLINE='1',
                   PYTHONNOUSERSITE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        logfile = out / f'worker-{i}.log'
        print(f'{args.dataset} worker {i + 1}/{workers} on GPU {gpu}: {logfile.name}', flush=True)
        cmd = [python, '-u', str(ROOT / 'evaluate.py'), *common, '--output', str(out),
               '--shards', str(workers), '--shard', str(i)]
        with logfile.open('x') as log:
            run = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        if run.returncode:
            raise RuntimeError(f'Worker failed. See {logfile.name}')

    lanes = min(workers, len(devices) * args.workers_per_gpu)
    def on_lane(j):
        for i in range(j, workers, lanes):
            worker(i)
    with ThreadPoolExecutor(max_workers=lanes) as executor:
        list(executor.map(on_lane, range(lanes)))
    report_success(out, args.dataset, SEEDS if args.seed is None else [args.seed])


if __name__ == '__main__':
    main()
