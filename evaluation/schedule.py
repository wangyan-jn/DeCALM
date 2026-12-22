"""Run complete benchmark groups using the recorded order of random draws."""

import random
from contextlib import ExitStack


def seed_case(master, task, episode, start, np, torch):
    # Stable regardless of evaluation order, number of workers or Python's hash seed.
    values = np.random.SeedSequence([master, ('cube', 'drawer', 'faucet').index(task),
                                    episode, start]).generate_state(5)
    streams = dict(zip(('python', 'numpy', 'slots', 'planner', 'env'), map(int, values)))
    random.seed(streams['python'])
    np.random.seed(streams['numpy'])
    streams['cpu'] = streams.pop('slots')
    torch.manual_seed(streams['cpu'])
    streams['planner'] = int(master)
    return streams


def drawer_group(model, data, cfg, dataset, trials, indices, master, np, torch):
    """Keep one independent policy per environment, scheduling active cases in order."""
    from evaluation.tasks import rollout
    rng = torch.Generator(device='cuda').manual_seed(master)
    slot_seed = master
    slots = torch.Generator(device='cuda').manual_seed(slot_seed)
    active = {}
    with ExitStack() as resources:
        while indices:
            for i in indices.copy():
                if i not in active:
                    ep, start = (trials[i][k] for k in ('episode_idx', 'start_step'))
                    initial, target = dataset.pair(ep, start, cfg['goal_offset'])
                    # Drawer uses the same evaluation seed for every inference generator.
                    random.seed(master)
                    np.random.seed(master)
                    torch.manual_seed(master)
                    streams = dict(python=master, numpy=master, cpu=master, env=master,
                                   slots=master, planner=master)
                    fixed = {k: int(np.asarray(v).item()) for k, v in initial.items()
                             if k == 'seed' or k.endswith('_seed')}
                    record = dict(task=data.name, master_seed=master, case=i, episode=ep,
                                  start=start, goal=start + cfg['goal_offset'],
                                  streams=streams, fixed=fixed, planner_offsets=[], slot_offsets=[])
                    iterator = rollout(model, data, cfg, initial, target, streams, rng)
                    resources.callback(iterator.close)
                else:
                    iterator, record, states = active[i]
                    random.setstate(states[0])
                    np.random.set_state(states[1])
                    torch.set_rng_state(states[2])

                torch.cuda.set_rng_state(slots.get_state())
                record['slot_offsets'].append(slots.get_offset())
                record['planner_offsets'].append(rng.get_offset())
                try:
                    try:
                        with torch.no_grad():
                            next(iterator)
                    finally:
                        slots.set_state(torch.cuda.get_rng_state())
                except StopIteration as done:
                    indices.remove(i)
                    active.pop(i, None)
                    actions, success = done.value
                    yield i, record, actions, success
                else:
                    states = (random.getstate(), np.random.get_state(),
                              torch.get_rng_state())
                    active[i] = iterator, record, states


def faucet_group(model, data, cfg, dataset, trials, indices, master, np, torch):
    """Use the original joint policy call on all active Meta-World episodes."""
    from evaluation.tasks import EnvPool, MegaWrapper, gym, policy, policy_inputs
    def make():
        env = gym.make(cfg['env'], max_episode_steps=2 * cfg['budget'], **cfg['options'])
        return MegaWrapper(env, image_shape=(224, 224))
    n = len(indices)
    slot_seed = master
    rng = torch.Generator(device='cuda').manual_seed(master)
    samples = [dataset.pair(trials[i]['episode_idx'], trials[i]['start_step'], cfg['goal_offset'])
               for i in indices]
    records = []
    for i, (initial, target) in zip(indices, samples):
        ep, start = (trials[i][k] for k in ('episode_idx', 'start_step'))
        env_seed = int(np.random.SeedSequence([master, 2,
                                               ep, start]).generate_state(5)[4])
        streams = dict(slots=slot_seed, planner=master, cpu=master, python=master,
                       numpy=master, env=env_seed)
        fixed = {k: int(np.asarray(v).item()) for k, v in initial.items()
                 if k == 'seed' or k.endswith('_seed')}
        records.append(dict(task=data.name, master_seed=master, case=i, episode=ep, start=start,
                            goal=start + cfg['goal_offset'], streams=streams, fixed=fixed,
                            planner_offsets=[], slot_offsets=[]))
    random.seed(master)
    np.random.seed(master)
    torch.manual_seed(master)
    torch.cuda.manual_seed_all(slot_seed)
    model.clear_cache()
    pool = EnvPool([make] * n)
    try:
        pool.action_space.seed(master)
        for env, rec in zip(pool.envs, records):
            env.action_space.seed(rec['streams']['env'])
        options = [env.unwrapped.reset_options_from_dataset(sample[0])
                   for env, sample in zip(pool.envs, samples)]
        _, info = pool.reset(seed=[r['fixed']['seed'] for r in records], options=options)
        goal = {}
        for k in ('pixels', 'proprio'):
            info[k] = np.stack([x[k] for x, _ in samples])[:,None].copy()
            goal['goal' if k == 'pixels' else 'goal_proprio'] = np.stack([y[k] for _, y in samples])[:,None]
        planner = policy(model, data, cfg, master)
        planner.solver.torch_gen = rng
        planner.set_env(pool)
        # On the verified GPUs, each active case consumes four Philox
        # counter units per stream per replan. Check this at runtime.
        acts = [[] for _ in indices]
        alive = np.ones(n, dtype=bool)
        success = np.zeros(n, dtype=bool)
        slot = torch.cuda.default_generators[0]
        for step in range(cfg['budget']):
            info.update({k:v.copy() for k,v in goal.items()})
            if step % planner.flatten_receding_horizon == 0:
                start_c, start_s = rng.get_offset(), slot.get_offset()
                for rank, row in enumerate(np.flatnonzero(alive)):
                    records[row]['planner_offsets'].append(start_c + rank * 4)
                    records[row]['slot_offsets'].append(start_s + rank * 4)
            with torch.no_grad():
                command = planner.get_action(policy_inputs(info))
            if step % planner.flatten_receding_horizon == 0:
                expected = 4 * int(alive.sum())
                if (rng.get_offset() - start_c, slot.get_offset() - start_s) != (expected, expected):
                    raise RuntimeError("Unexpected CUDA RNG stride for this GPU or group.")
            _, _, done, truncated, info = pool.step(command, mask=alive)
            for i in np.flatnonzero(alive):
                acts[i].append(command[i].copy())
            success |= done
            alive &= ~(done | truncated)
            if not alive.any():
                break
        for i, rec, actions, flag in zip(indices, records, acts, success):
            yield i, rec, np.stack(actions), bool(flag)
    finally:
        pool.close()


def cube_group(model, data, cfg, dataset, master, np, torch):
    from evaluation.tasks import cases, rollout

    trials = cases(data, master)
    if len(trials) != 50:
        raise ValueError("Expected the complete 50-case group.")
    planner = torch.Generator(device='cuda').manual_seed(master)
    slots = torch.Generator(device='cuda').manual_seed(master)
    active = {}
    states = {}
    with ExitStack() as stack:
        for i, pair in enumerate(trials):
            ep, start = pair['episode_idx'], pair['start_step']
            initial, target = dataset.pair(ep, start, cfg['goal_offset'])
            streams = seed_case(master, 'cube', ep, start, np, torch)
            streams['slots'] = master
            record = dict(task='cube', master_seed=master, case=i, episode=ep, start=start,
                          goal=start+cfg['goal_offset'], streams=streams, fixed={},
                          planner_offsets=[], slot_offsets=[])
            it = rollout(model, data, cfg, initial, target, streams, planner)
            stack.callback(it.close)
            active[i] = (it, record)

        while active:
            previous_key = previous_offset = None
            for i, (it, record) in list(active.items()):
                # The old cache keyed consecutive initial observations by
                # episode ID and reset step. Preserve its RNG consumption,
                # but always encode this case's own observations and goal.
                key = (record['episode'], 0) if not record['slot_offsets'] else (i, 1)
                if key == previous_key:
                    slots.set_offset(previous_offset)
                previous_key, previous_offset = key, slots.get_offset()
                record['slot_offsets'].append(previous_offset)
                record['planner_offsets'].append(planner.get_offset())
                ep, start = record['episode'], record['start']
                if len(record['slot_offsets']) == 1:
                    seed_case(master, 'cube', ep, start, np, torch)
                else:
                    host = states.pop(i)
                    random.setstate(host[0])
                    np.random.set_state(host[1])
                    torch.set_rng_state(host[2])
                torch.cuda.set_rng_state(slots.get_state())
                try:
                    with torch.no_grad():
                        next(it)
                except StopIteration as done:
                    del active[i]
                    actions, success = done.value
                    yield i, record, actions, success
                else:
                    states[i] = (random.getstate(), np.random.get_state(), torch.get_rng_state())
                finally:
                    slots.set_state(torch.cuda.get_rng_state())
