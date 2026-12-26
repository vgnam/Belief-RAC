"""Train or evaluate a method on a MATE scenario.

Examples (run from the repository root):

    python src/main.py --env mate_4v8_9 --alg belief_rac
    python src/main.py --env mate_4v2_9 --alg rac with seed=2 use_wandb=True

Any key of the merged configuration can be overridden after ``with``.
"""

import argparse
import collections.abc
import os
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch as th
import yaml
from sacred import SETTINGS, Experiment
from sacred.observers import FileStorageObserver
from sacred.utils import apply_backspaces_and_linefeeds

from src.run import run
from src.utils.logging import get_logger

CONFIG_DIR = Path(__file__).resolve().parent / "config"

# File-descriptor capture is not available on Windows.
SETTINGS["CAPTURE_MODE"] = "sys" if os.name == "nt" else "fd"
logger = get_logger()

ex = Experiment("belief-rac")
ex.logger = logger
ex.captured_out_filter = apply_backspaces_and_linefeeds


@ex.main
def my_main(_run, _config, _log):
    config = config_copy(_config)
    np.random.seed(config["seed"])
    th.manual_seed(config["seed"])
    config["env_args"]["seed"] = config["seed"]
    run(_run, config, _log)


def config_copy(config):
    if isinstance(config, dict):
        return {k: config_copy(v) for k, v in config.items()}
    if isinstance(config, list):
        return [config_copy(v) for v in config]
    return deepcopy(config)


def recursive_dict_update(d, u):
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = recursive_dict_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d


def load_config(name, subfolder, inheritance_stack=()):
    """Load a config and recursively merge its optional ``extends`` parent."""
    if name in inheritance_stack:
        chain = " -> ".join(inheritance_stack + (name,))
        raise ValueError(f"Circular config inheritance: {chain}")

    with open(CONFIG_DIR / subfolder / f"{name}.yaml") as config_file:
        config = yaml.safe_load(config_file) or {}

    parent_name = config.pop("extends", None)
    if parent_name is None:
        return config
    parent = load_config(parent_name, subfolder, inheritance_stack + (name,))
    return recursive_dict_update(parent, config)


def build_config(env, alg):
    """Merge default.yaml, the scenario and the method, in this order."""
    with open(CONFIG_DIR / "default.yaml") as config_file:
        config = yaml.safe_load(config_file)
    config = recursive_dict_update(config, load_config(env, "envs"))
    return recursive_dict_update(config, load_config(alg, "algs"))


def available(subfolder):
    return sorted(path.stem for path in (CONFIG_DIR / subfolder).glob("*.yaml"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--env", default="mate_4v8_9", choices=available("envs"))
    parser.add_argument("--alg", default="belief_rac", choices=available("algs"))
    args, sacred_args = parser.parse_known_args()

    config = build_config(args.env, args.alg)
    ex.add_config(config)
    ex.observers.append(
        FileStorageObserver(str(ROOT / "results" / "sacred" / args.env / args.alg))
    )
    ex.run_commandline([sys.argv[0]] + sacred_args)
