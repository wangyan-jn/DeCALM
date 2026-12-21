"""Gymnasium entry points for the two MetaWorld evaluation protocols."""


def register_mw():
    """Defer imports so each task can use its own MuJoCo and Gymnasium versions."""
    import gymnasium as gym

    tasks = {
        "swm/MetaWorldDrawerContinuousDynamicPhysical-v0": "drawer:DrawerOpenEnv",
        "swm/FaucetOpenVisual-v0": "faucet:FaucetOpenEnv",
    }
    for task, entry_point in tasks.items():
        if task not in gym.envs.registry:
            gym.register(
                id=task,
                entry_point=f"{__name__}.{entry_point}",
                disable_env_checker=True,
            )
