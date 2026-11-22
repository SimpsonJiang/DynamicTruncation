import atexit

from . import parallel, wrappers


def make_envs(config, *, physics=False, eval_at_last=False):
    suite = config.task.split("_", 1)[0]
    if physics and suite != "dmc":
        raise ValueError("Online physics labels and reconstruction require DMC")

    if suite == "isaaclab":
        if eval_at_last:
            raise ValueError("eval_at_last requires separate evaluation environments, which IsaacLab does not support")
        return _make_isaaclab_envs(config)

    def env_constructor(idx):
        return lambda: make_env(config, idx, physics=physics)

    train_envs = parallel.ParallelEnv(env_constructor, config.env_num, config.device, physics=physics)
    eval_envs = None if eval_at_last else make_eval_envs(config)
    obs_space = train_envs.observation_space
    act_space = train_envs.action_space
    return train_envs, eval_envs, obs_space, act_space


def make_eval_envs(config, *, episodes=None):
    """Create evaluation workers separately, including after training has finished."""
    count = int(config.eval_episode_num if episodes is None else episodes)
    if count <= 0:
        return None
    if config.task.startswith("isaaclab_"):
        raise ValueError("IsaacLab does not support separate evaluation environments")
    return parallel.ParallelEnv(lambda idx: lambda: make_env(config, idx), count, config.device)


def _make_isaaclab_envs(config):
    if int(config.eval_episode_num) > 0:
        raise ValueError(
            "IsaacLab environments do not support separate eval envs yet. Set eval_episode_num: 0 in the env config."
        )

    # AppLauncher must be created before any isaaclab.* module is imported.
    from isaaclab.app import AppLauncher

    headless = getattr(config, "headless", True)
    launcher = AppLauncher(headless=headless, enable_cameras=True)
    sim_app = launcher.app

    from envs.isaaclab import IsaacLabVecEnv, create_isaaclab_env

    raw_env = create_isaaclab_env(config)

    train_envs = IsaacLabVecEnv(raw_env, simulation_app=sim_app, image_size=tuple(config.size))

    # Ensure the SimulationApp is shut down cleanly on process exit.
    atexit.register(train_envs.close)

    eval_envs = None  # Not supported yet for IsaacLab.

    obs_space = train_envs.observation_space
    act_space = train_envs.action_space
    return train_envs, eval_envs, obs_space, act_space


def make_env(config, id, *, physics=False):
    suite, task = config.task.split("_", 1)
    if suite == "dmc":
        import envs.dmc as dmc

        env = dmc.DeepMindControl(task, config.action_repeat, config.size, seed=config.seed + id)
        env = wrappers.NormalizeActions(env)
    elif suite == "atari":
        import envs.atari as atari

        env = atari.Atari(
            task,
            config.action_repeat,
            config.size,
            gray=config.gray,
            noops=config.noops,
            lives=config.lives,
            sticky=config.sticky,
            actions=config.actions,
            length=config.time_limit,
            pooling=config.pooling,
            aggregate=config.aggregate,
            resize=config.resize,
            autostart=config.autostart,
            clip_reward=config.clip_reward,
            seed=config.seed + id,
        )
        env = wrappers.OneHotAction(env)
    elif suite == "memorymaze":
        from envs.memorymaze import MemoryMaze

        env = MemoryMaze(task, seed=config.seed + id)
        env = wrappers.OneHotAction(env)
    elif suite == "crafter":
        import envs.crafter as crafter

        env = crafter.Crafter(task, config.size, seed=config.seed + id)
        env = wrappers.OneHotAction(env)
    elif suite == "metaworld":
        import envs.metaworld as metaworld

        env = metaworld.MetaWorld(
            task,
            config.action_repeat,
            config.size,
            config.camera,
            config.seed + id,
        )
    else:
        raise NotImplementedError(suite)
    time_limit = wrappers.TimeLimit(env, config.time_limit // config.action_repeat)
    env = wrappers.Dtype(time_limit)
    if physics:
        from reconstruction.environment import OnlinePhysicsEnv

        env = OnlinePhysicsEnv(env, config, time_limit=time_limit)
    return env
