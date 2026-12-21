"""Run DeCALM planning from the released checkpoint, fixed test pairs and seeds."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 123, 3407)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def manifest(task, checkpoint, data, cfg, torch):
    packages = ['torch', 'torchvision', 'numpy', 'Pillow', 'mujoco', 'gymnasium',
                'transformers', 'scikit-learn', 'scipy', 'PyOpenGL', 'einops']
    if task == 'cube':
        packages.extend(['ogbench', 'dm-control'])
    elif task == 'drawer':
        packages.append('metaworld')
    try:
        driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                          '--format=csv,noheader'], text=True).splitlines()[0]
    except (OSError, subprocess.CalledProcessError):
        driver = None
    files = [Path(__file__).resolve()] + sorted((ROOT / 'evaluation').rglob('*.py'))
    return dict(task=task, config=cfg, checkpoint=digest(checkpoint),
                inputs={str(p.relative_to(data)): digest(p) for p in sorted(data.rglob('*')) if p.is_file()},
                source={str(p.relative_to(ROOT)): digest(p) for p in files},
                python=platform.python_version(), system=platform.platform(),
                packages={p: (__import__("PIL").__version__ if p == "Pillow" else importlib.metadata.version(p)) for p in packages},
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), driver=driver,
                gpu=torch.cuda.get_device_name(), visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                render_backend=os.environ['MUJOCO_GL'], egl_device=os.getenv('MUJOCO_EGL_DEVICE_ID'),
                cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                flash_sdp=torch.backends.cuda.flash_sdp_enabled(), efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                cublas=os.environ['CUBLAS_WORKSPACE_CONFIG'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['cube', 'drawer', 'faucet'])
    parser.add_argument('--seed', type=int, choices=SEEDS, help='Defaults to all three benchmark seeds.')
    parser.add_argument('--shards', type=int, default=1, help='Number of parallel workers.')
    parser.add_argument('--shard', type=int, default=0, help='Zero-based worker index.')
    parser.add_argument('--output', type=Path, required=True, help='Use a fresh directory for each run.')
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error('Require 0 <= shard < shards.')
    task = args.dataset
    weight = 'faucet_no_bd' if task == 'faucet' else task
    checkpoint = ROOT / 'checkpoints' / (weight + '.pt')
    if not checkpoint.is_file():
        parser.error(f'Place {weight}.pt in checkpoints/ before running.')
    if task == 'faucet':
        print('Faucet uses the archived variant without backdoor adjustment.', flush=True)

    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[var] = '1'
    import numpy as np
    import torch
    from evaluation.model import load_model
    from evaluation.tasks import Dataset, cases, settings
    from evaluation.schedule import cube_group, drawer_group, faucet_group
    if not torch.cuda.is_available():
        parser.error('A CUDA GPU is required.')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    data = ROOT / 'data' / task
    dataset = Dataset(data)
    cfg = settings(task)
    cfg['weights'] = weight
    cfg['group_size'] = 50 if task == 'cube' else 8
    cfg['schedule'] = {'drawer': 'independent policies', 'cube': 'grouped slot draws',
                       'faucet': 'joint policy'}[task]
    if task == 'drawer':
        cfg['drawer_slots'] = json.loads((ROOT / 'evaluation/drawer_slots.json').read_text())
    work = []
    for master in SEEDS if args.seed is None else [args.seed]:
        trials = cases(data, master)
        if len(trials) != (50 if task == 'cube' else 64):
            raise ValueError('Incomplete evaluation list.')
        for start in range(0, len(trials), cfg['group_size']):
            work.append((master, trials, start))
    work = work[args.shard::args.shards]
    if not work:
        parser.error('No groups assigned to this worker.')
    out = args.output / task
    out.mkdir(exist_ok=True, parents=True)
    metadata = manifest(task, checkpoint, data, cfg, torch)
    info = json.dumps(metadata, sort_keys=True, indent=2)
    run = hashlib.sha256(info.encode()).hexdigest()
    (out / f'run-{run}.json').write_text(info)
    model = load_model(checkpoint).cuda().eval().requires_grad_(False)
    if model.task != task or (model.background_adjustment is None) != (task == 'faucet'):
        raise ValueError('Incorrect checkpoint variant or task.')

    total = successes = 0
    for master, trials, first in work:
        indices = list(range(first, first + cfg['group_size']))
        if any((out / f'{master}-{i:03d}.npz').exists() for i in indices):
            raise FileExistsError('Choose a fresh output directory for each run.')
        if task == 'cube':
            group = cube_group(model, data, cfg, dataset, master, np, torch)
        else:
            run_group = drawer_group if task == 'drawer' else faucet_group
            group = run_group(model, data, cfg, dataset, trials, indices, master, np, torch)
        try:
            for i, record, actions, success in group:
                with (out / f'{master}-{i:03d}.npz').open('xb') as f:
                    np.savez(f, run=run, record=json.dumps(record, sort_keys=True),
                             actions=actions, success=success)
                successes += int(success)
                total += 1
                print(f'{task} seed={master} case={i} steps={len(actions)} '
                      f'success={int(success)} total={successes}/{total}', flush=True)
        finally:
            group.close()
    print(f'{task}: {successes}/{total} ({100*successes/total:.2f}%)', flush=True)


if __name__ == '__main__':
    main()
