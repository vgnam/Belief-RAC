import datetime
import os
import pprint
import time
from types import SimpleNamespace as SN

import torch as th

from src.components.episode_buffer import ReplayBuffer
from src.components.transforms import OneHot
from src.controllers import REGISTRY as mac_REGISTRY
from src.learners import REGISTRY as le_REGISTRY
from src.runners import REGISTRY as r_REGISTRY
from src.utils.logging import Logger
from src.utils.timehelper import time_left, time_str


def run(_run, _config, _log):
    _config = args_sanity_check(_config, _log)
    args = SN(**_config)
    args.device = "cuda:{}".format(args.device) if args.use_cuda else "cpu"

    logger = Logger(_log)
    _log.info("Experiment Parameters:\n\n" + pprint.pformat(_config, indent=4, width=1) + "\n")

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    args.unique_token = "{}_seed_{}_{}".format(args.name, args.seed, timestamp)
    args.scenario = os.path.splitext(args.env_args["mate_config"])[0]

    logger.setup_csv(
        os.path.join(
            args.local_results_path, "metrics", args.scenario, args.name,
            args.unique_token, "metrics.csv",
        ),
        {
            "run_id": args.unique_token,
            "algorithm": args.name,
            "scenario": args.scenario,
            "seed": args.seed,
        },
    )
    if args.use_tensorboard:
        logger.setup_tb(os.path.join(
            args.local_results_path, "tb_logs", args.scenario, args.name, args.unique_token
        ))
    if args.use_wandb:
        logger.setup_wandb(
            config=_config,
            project=args.wandb_project,
            entity=args.wandb_entity,
            group=args.wandb_group,
            tags=[args.scenario, args.name],
            mode=args.wandb_mode,
            run_name=args.wandb_run_name or args.unique_token,
            directory=os.path.join(args.local_results_path, "wandb"),
        )
    logger.setup_sacred(_run)

    # Always flush the loggers, including for failed runs.
    try:
        run_sequential(args=args, logger=logger)
    finally:
        logger.close()


def evaluate_sequential(args, runner):
    for _ in range(max(1, args.test_nepisode // runner.batch_size)):
        runner.run(test_mode=True)


def load_checkpoint(args, learner, logger):
    """Load the checkpoint closest to ``load_step`` (0: latest); return its step."""
    steps = [
        int(name) for name in os.listdir(args.checkpoint_path)
        if name.isdigit() and os.path.isdir(os.path.join(args.checkpoint_path, name))
    ]
    if not steps:
        raise FileNotFoundError(f"No checkpoint found in {args.checkpoint_path}")
    if args.load_step == 0:
        step = max(steps)
    else:
        step = min(steps, key=lambda x: abs(x - args.load_step))
    path = os.path.join(args.checkpoint_path, str(step))
    logger.console_logger.info("Loading model from {}".format(path))
    learner.load_models(path)
    return step


def run_sequential(args, logger):
    runner = r_REGISTRY[args.runner](args=args, logger=logger)

    env_info = runner.get_env_info()
    args.n_agents = env_info["n_agents"]
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]
    args.obs_shape = env_info["obs_shape"]
    on_policy = bool(getattr(args, "on_policy", False))

    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": th.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}

    # IPPO trains on the rollout it has just collected and needs no replay.
    buffer = ReplayBuffer(
        scheme, groups,
        args.batch_size_run if on_policy else args.buffer_size,
        env_info["episode_limit"] + 1,
        preprocess=preprocess,
        device="cpu" if args.buffer_cpu_only else args.device,
    )

    mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)
    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)
    learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)
    if args.use_cuda:
        learner.cuda()

    if args.checkpoint_path != "":
        runner.t_env = load_checkpoint(args, learner, logger)
        if args.evaluate:
            evaluate_sequential(args, runner)
            runner.close_env()
            logger.log_stat("episode", 0, runner.t_env)
            logger.print_recent_stats()
            return

    def save_models():
        path = os.path.join(
            args.local_results_path, "models", args.scenario, args.name,
            args.unique_token, str(runner.t_env),
        )
        os.makedirs(path, exist_ok=True)
        logger.console_logger.info("Saving models to {}".format(path))
        learner.save_models(path)

    episode = 0
    last_test_T = -args.test_interval - 1
    last_log_T = 0
    model_save_time = 0
    start_time = last_time = time.time()
    logger.console_logger.info("Beginning training for {} timesteps".format(args.t_max))

    while runner.t_env < args.t_max:
        # Collect complete episodes.
        with th.no_grad():
            episode_batch = runner.run(test_mode=False)

        if on_policy:
            episode_sample = episode_batch[:, :episode_batch.max_t_filled()]
            if episode_sample.device != args.device:
                episode_sample.to(args.device)
            learner.train(episode_sample, runner.t_env, episode)
        else:
            buffer.insert_episode_batch(episode_batch)
            if buffer.can_sample(args.batch_size):
                for _ in range(args.training_iters):
                    episode_sample = buffer.sample(args.batch_size)
                    episode_sample = episode_sample[:, :episode_sample.max_t_filled()]
                    if episode_sample.device != args.device:
                        episode_sample.to(args.device)
                    learner.train(episode_sample, runner.t_env, episode)

        # Evaluate greedily once in a while.
        if (runner.t_env - last_test_T) / args.test_interval >= 1.0:
            logger.console_logger.info("t_env: {} / {}".format(runner.t_env, args.t_max))
            logger.console_logger.info("Estimated time left: {}. Time passed: {}".format(
                time_left(last_time, last_test_T, runner.t_env, args.t_max),
                time_str(time.time() - start_time),
            ))
            last_time = time.time()
            last_test_T = runner.t_env
            evaluate_sequential(args, runner)

        if args.save_model and (
            runner.t_env - model_save_time >= args.save_model_interval
            or model_save_time == 0
        ):
            model_save_time = runner.t_env
            save_models()

        episode += args.batch_size_run

        if runner.t_env - last_log_T >= args.log_interval:
            logger.log_stat("episode", episode, runner.t_env)
            logger.print_recent_stats()
            last_log_T = runner.t_env

    if args.save_model:
        save_models()
    runner.close_env()
    logger.console_logger.info("Finished Training")


def args_sanity_check(config, _log):
    if config["use_cuda"] and not th.cuda.is_available():
        config["use_cuda"] = False
        _log.warning("use_cuda was switched off because no CUDA device is available.")

    # Evaluation runs whole batches of episodes.
    n_envs = config["batch_size_run"]
    config["test_nepisode"] = max(config["test_nepisode"] // n_envs, 1) * n_envs
    return config
