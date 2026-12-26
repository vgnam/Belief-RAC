from types import SimpleNamespace

import pytest
import torch as th

from src.components.episode_buffer import EpisodeBatch
from src.controllers import REGISTRY as mac_REGISTRY
from src.learners import REGISTRY as le_REGISTRY
from src.main import build_config

BATCH, STEPS, CAMERAS, ACTIONS = 2, 6, 4, 25


class RecordingLogger:
    def __init__(self):
        self.stats = {}
        self.console_logger = SimpleNamespace(info=lambda *args: None)

    def log_stat(self, name, value, timestep):
        self.stats[name] = float(value)


def make_learner(env, alg):
    config = build_config(env, alg)
    args = SimpleNamespace(**config, n_agents=CAMERAS, n_actions=ACTIONS)
    args.device = "cpu"
    args.obs_shape = (
        22 + 5 * args.mate_num_targets + 4 * args.mate_num_obstacles + 7 * CAMERAS
    )
    agents = {"group": "agents"}
    scheme = {
        "obs": {"vshape": args.obs_shape, **agents},
        "actions": {"vshape": (1,), "dtype": th.long, **agents},
        "actions_onehot": {"vshape": (ACTIONS,), **agents},
        "avail_actions": {"vshape": (ACTIONS,), "dtype": th.int, **agents},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    batch = EpisodeBatch(scheme, {"agents": CAMERAS}, BATCH, STEPS)
    data = batch.data.transition_data
    data["obs"].uniform_(-1.0, 1.0)
    data["obs"][..., 3] = th.arange(CAMERAS).float()
    data["actions"].random_(0, ACTIONS)
    data["actions_onehot"].scatter_(-1, data["actions"], 1.0)
    data["avail_actions"].fill_(1)
    data["reward"].uniform_(0.0, 50.0)
    data["filled"].fill_(1)
    data["terminated"][:, -2] = 1

    logger = RecordingLogger()
    mac = mac_REGISTRY[args.mac](scheme, {"agents": CAMERAS}, args)
    learner = le_REGISTRY[args.learner](mac, scheme, logger, args)
    return learner, mac, batch, logger


@pytest.mark.parametrize("env", ["mate_4v8_9", "mate_4v8_0", "mate_4v2_9"])
@pytest.mark.parametrize("alg", [
    "iql", "rac", "belief_rac", "belief_rac_wo_aux_loss",
    "belief_rac_wo_temporal_prior", "belief_rac_wo_adaptive_optimism",
    "belief_rac_wo_optimism_floor", "belief_rac_posterior_only",
])
def test_training_step_is_finite_and_acts(env, alg):
    th.manual_seed(0)
    learner, mac, batch, logger = make_learner(env, alg)
    before = [p.detach().clone() for p in learner.params]
    for step in range(2):
        learner.train(batch, t_env=(step + 1) * 10_000, episode_num=step)

    assert all(th.isfinite(p).all() for p in learner.params)
    assert any(not th.equal(a, b) for a, b in zip(before, learner.params))
    assert all(value == value for value in logger.stats.values())

    mac.init_hidden(BATCH)
    for t in range(STEPS):
        actions = mac.select_actions(batch, t_ep=t, t_env=0, test_mode=True)
    assert actions.shape == (BATCH, CAMERAS)


def test_belief_is_trained_through_the_td_loss_without_the_auxiliary_loss():
    th.manual_seed(0)
    learner, mac, batch, _ = make_learner("mate_4v8_9", "belief_rac_wo_aux_loss")
    learner.train(batch, t_env=10_000, episode_num=0)
    assert mac.context_model.evidence_head.weight.grad.abs().sum() > 0


def test_optimism_bounds_of_the_ablations():
    for alg, expected in [
        ("belief_rac_posterior_only", 0.0),
        ("belief_rac_wo_adaptive_optimism", 0.5),
    ]:
        learner, _, batch, logger = make_learner("mate_4v8_9", alg)
        learner.train(batch, t_env=10_000, episode_num=0)
        assert logger.stats["context_optimism_weight"] == pytest.approx(expected)
