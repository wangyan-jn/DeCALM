"""Compare two separate DeCALM runs, including actual actions in execution order."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import ROOT, SEEDS, digest


def load(path):
    with np.load(path, allow_pickle=False) as f:
        record = json.loads(str(f['record']))
        flag = f['success']
        if flag.shape != () or flag.dtype != np.bool_:
            raise ValueError(f'{path.name}: invalid success flag')
        return str(f['run']), record, f['actions'], bool(flag)


def check_run(root, task, run_id, checked):
    path = root / task / f'run-{run_id}.json'
    if path not in checked:
        if digest(path) != run_id:
            raise ValueError(f'{path.name}: invalid run metadata digest')
        info = json.loads(path.read_text())
        if info['task'] != task or not info['deterministic_algorithms']:
            raise ValueError(f'{path.name}: unexpected protocol')
        checked[path] = info
    return checked[path]


def protocol_hash(manifest):
    """Fingerprint the inputs, settings and inference code independently of GPU numbering."""
    payload = {key: manifest[key] for key in ('config', 'source', 'inputs', 'task')}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def verify(first, second, task, only_seed=None, only_case=None):
    if first.resolve() == second.resolve():
        raise ValueError('Use separate output directories from independent processes.')
    checked = {}
    result = {}
    d = ROOT / 'data' / task / 'cases'
    for seed in (SEEDS if only_seed is None else [only_seed]):
        lists = [d / f'{seed}.json'] if task == 'cube' else [d / f'shard{i:02}.json' for i in range(8)]
        pairs = [p for file in lists for p in json.loads(file.read_text())]
        count = 50 if task == 'cube' else 64
        if len(pairs) != count or (only_case is not None and not 0 <= only_case < count):
            raise ValueError('Unexpected case list or out-of-range index.')
        flags, steps = [], 0
        trace = hashlib.sha256()
        for i in range(count) if only_case is None else [only_case]:
            name = f'{seed}-{i:03d}.npz'
            a, b = (root / task / name for root in (first, second))
            if a.samefile(b):
                raise ValueError(f'{name}: both paths reference the same file')
            ha, ra, xa, sa = load(a)
            hb, rb, xb, sb = load(b)
            cfg = check_run(first, task, ha, checked)['config']
            check_run(second, task, hb, checked)
            if ha != hb or ra != rb:
                raise ValueError(f'{task}/{name}: settings, hardware, seeds or inputs differ')
            if (ra['task'], ra['master_seed'], ra['case'], ra['episode'], ra['start'], ra['goal']) != (
                    task, seed, i, pairs[i]['episode_idx'], pairs[i]['start_step'],
                    pairs[i]['start_step'] + cfg['goal_offset']):
                raise ValueError(f'{task}/{name}: wrong episode, start or goal')
            if (xa.ndim != 2 or xa.shape[1] != (5 if task == 'cube' else 4) or
                    not 0 < len(xa) <= cfg['budget'] or not np.isfinite(xa).all()):
                raise ValueError(f'{task}/{name}: invalid actions')
            if xa.shape != xb.shape or xa.dtype != xb.dtype:
                raise ValueError(f'{task}/{name}: action lengths, dimensions or dtypes differ')
            if xa.tobytes() != xb.tobytes():
                step = next(k for k in range(len(xa)) if xa[k].tobytes() != xb[k].tobytes())
                raise ValueError(f'{task}/{name}: first action mismatch at step {step}')
            if sa != sb:
                raise ValueError(f'{task}/{name}: success flags differ')
            flags.append(sa)
            steps += len(xa)
            trace.update(json.dumps(ra, sort_keys=True).encode())
            trace.update(str((xa.dtype.str, xa.shape, sa)).encode())
            trace.update(xa.tobytes())
        result[str(seed)] = dict(successes=sum(flags), cases=len(flags), steps=steps,
                                 trace_sha256=trace.hexdigest())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--dataset', choices=['cube', 'drawer', 'faucet'])
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--case', type=int, help='Zero-based index. Requires --seed.')
    parser.add_argument('--json', type=Path, help='Write the verified results to a new JSON file.')
    reference_file = ROOT / 'reference.json'
    refs = json.loads(reference_file.read_text()) if reference_file.exists() else {}
    parser.add_argument('--reference', choices=sorted(refs),
                        help='Also compare each seed with the independently verified release traces.')
    args = parser.parse_args()
    if args.reference and args.case is not None:
        parser.error('Release fingerprints cover whole seeds, so omit --case.')
    if args.case is not None and args.seed is None:
        parser.error('--case requires --seed')
    all_results = {}
    failed = []
    reference = refs.get(args.reference, {})
    if args.reference and args.dataset and args.dataset not in reference:
        parser.error(f'{args.reference} covers {", ".join(reference)}.')
    tasks = [args.dataset] if args.dataset else list(reference) or ['cube', 'drawer', 'faucet']
    for task in tasks:
        rows = verify(args.first, args.second, task, args.seed, args.case)
        all_results[task] = rows
        if args.reference:
            ref = reference[task]
            for seed, row in rows.items():
                target = ref['replay'][seed]
                print(f"{task} seed {seed}: {row['successes']}/{row['cases']} successes, "
                      f"release {target['successes']}/{target['cases']}.")
                if row['trace_sha256'] != target['trace_sha256']:
                    failed.append(f'{task} seed {seed}: trace differs')
            ids = {load(args.first / task / f'{seed}-{i:03d}.npz')[0]
                   for seed, row in rows.items() for i in range(row['cases'])}
            for run in sorted(ids):
                metadata = json.loads((args.first / task / f'run-{run}.json').read_text())
                if metadata['checkpoint'] != ref['checkpoint']:
                    failed.append(f'{task} {run[:8]}: checkpoint hash differs')
                # Also accept the original v1.0 runner from before the checkpoint rename.
                if protocol_hash(metadata) not in (ref['protocol_sha256'], ref['v1_0_protocol_sha256']):
                    failed.append(f'{task} {run[:8]}: inputs, code or configuration differ')
                if any(metadata[k] != v for k, v in ref['environment'].items()):
                    print(f"{task} {run[:8]}: setup differs from reference. "
                          f"Reference used {ref['environment']['gpu']}, "
                          f"torch {ref['environment']['packages']['torch']}.")
        hits, total, steps = (sum(r[key] for r in rows.values()) for key in ('successes', 'cases', 'steps'))
        print(f'{task}: {hits}/{total} ({100*hits/total:.2f}%). '
              f'{steps} actions and {total} success flags match bit for bit.')
    if failed:
        raise SystemExit('Runs agree with each other. Differences from release: ' + ', '.join(failed))
    if args.json:
        with args.json.open('x') as f:
            json.dump(all_results, f, indent=2)
            f.write('\n')

    if args.reference:
        print('All requested checkpoint and trace fingerprints match the release.')


if __name__ == '__main__':
    main()
