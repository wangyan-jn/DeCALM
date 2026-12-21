"""Inspect the public input pairs and verify their hashes. Requires only NumPy."""
from argparse import ArgumentParser
import json

import numpy as np

from evaluate import ROOT, SEEDS, digest


def check_files(checks, base, prefix=None):
    count = 0
    for line in checks.read_text().splitlines():
        expected, name = line.split('  ', 1)
        if prefix and name.startswith('data/') and not name.startswith(f'data/{prefix}/'):
            continue
        if digest(base / name) != expected:
            raise ValueError(f'File differs from the release: {name}')
        count += 1
    print(f'Verified {count} file hashes.')


def inspect(task):
    folder = ROOT / 'data' / task
    cube = task == 'cube'
    keys = {'pixels', 'goal_pixels', 'proprio', 'goal_proprio'} | {
        'cube': {'qpos', 'qvel', 'variation_floor_color', 'variation_camera_angle_delta',
                 'variation_light_intensity', 'target_pos', 'target_quat'},
        'drawer': {'seed', 'task_index', 'background_base', 'background_dynamics', 'physical',
                   'background_seed', 'dynamics_seed', 'physical_seed', 'qpos', 'qvel',
                   'freeze_background'},
        'faucet': {'seed', 'visual_seed', 'state'},
    }[task]
    lists = ([f'{s}.json' for s in SEEDS] if cube else [f'shard{i:02}.json' for i in range(8)])
    found = set()
    near = 0
    for name in lists:
        cases = json.loads((folder / 'cases' / name).read_text())
        if len(cases) != (50 if cube else 8):
            raise ValueError(f'Unexpected number of cases in {name}')
        for row in cases:
            if set(row) != {'episode_idx', 'start_step'}:
                raise ValueError(f'Unexpected fields in {name}')
            file = folder / 'samples' / f"{row['episode_idx']}-{row['start_step']}.npz"
            if file in found:
                raise ValueError(f'Duplicate pair {file.name}')
            found.add(file)
            with np.load(file, allow_pickle=False) as sample:
                if set(sample.files) != keys or len(sample.files) != len(keys):
                    raise ValueError(f'Unexpected fields in {file.name}')
                for key in keys:
                    a = sample[key]
                    if not np.isfinite(a).all():
                        raise ValueError(f'Non-finite {file.name}/{key}')
                    if key.endswith('pixels') and (a.dtype != np.uint8 or a.shape != (224, 224, 3)):
                        raise ValueError(f'Invalid image in {file.name}')
                    if key.endswith('proprio') and a.shape != (19 if cube else 18,):
                        raise ValueError(f'Invalid low-dimensional state in {file.name}')
                if cube:
                    start = sample['qpos'][-7:-4].astype(float)
                    near += int(np.linalg.norm(start - sample['target_pos'].astype(float)) <= 0.04)
    if found != set((folder / 'samples').iterdir()):
        raise ValueError(f'Samples differ from the case list for {task}')
    with np.load(folder / 'bank.npz', allow_pickle=False) as bank:
        shape = bank['raw_action_bank'].shape
        if shape != ((157696, 25, 5) if cube else (300, 96, 4)):
            raise ValueError(f'Unexpected action bank dimensions for {task}')
    print(f'{task}: {len(found)} distinct pairs, {shape[0]} training action windows.')
    if cube:
        print(f'Cube starts within 4 cm of the goal: {near}/{len(found)}.')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('cube', 'drawer', 'faucet'))
    parser.add_argument('--weights', action='store_true', help='Also verify the selected checkpoints.')
    args = parser.parse_args()
    check_files(ROOT / 'SHA256SUMS', ROOT, args.dataset)
    w = ROOT / 'checkpoints'
    expected = {s.split('  ')[1]: s.split('  ')[0] for s in (w / 'SHA256SUMS').read_text().splitlines()}
    for task in ([args.dataset] if args.dataset else ('cube', 'drawer', 'faucet')):
        inspect(task)
        if args.weights:
            name = 'faucet_no_bd.pt' if task == 'faucet' else f'{task}.pt'
            if digest(w / name) != expected[name]:
                raise ValueError(f'Invalid checkpoint {name}')
            print(f'{name} verified.')


if __name__ == '__main__':
    main()
