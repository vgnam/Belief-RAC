import pytest

from src.main import available, build_config

SCENARIOS = {
    "mate_4v8_9": ("MATE-4v8-9.yaml", 8, 9),
    "mate_4v8_0": ("MATE-4v8-0.yaml", 8, 0),
    "mate_4v2_9": ("MATE-4v2-9.yaml", 2, 9),
}

ABLATIONS = {
    "belief_rac_wo_aux_loss": {"belief_loss_weight": 0.0},
    "belief_rac_wo_temporal_prior": {"belief_prior_strength": 0.0},
    "belief_rac_wo_adaptive_optimism": {
        "belief_optimism_min": 0.5, "belief_optimism_max": 0.5,
    },
    "belief_rac_wo_optimism_floor": {
        "belief_optimism_min": 0.0, "belief_optimism_max": 1.0,
    },
    "belief_rac_posterior_only": {
        "belief_optimism_min": 0.0, "belief_optimism_max": 0.0,
    },
}


def test_all_configs_are_covered():
    assert set(available("envs")) == set(SCENARIOS)
    assert set(available("algs")) == {"iql", "ippo", "rac", "belief_rac", *ABLATIONS}


@pytest.mark.parametrize("env", SCENARIOS)
@pytest.mark.parametrize("alg", ["iql", "ippo", "rac", "belief_rac"])
def test_scenarios_and_budget(env, alg):
    config = build_config(env, alg)
    mate_config, n_targets, n_obstacles = SCENARIOS[env]
    assert config["env_args"]["mate_config"] == mate_config
    assert config["mate_num_targets"] == n_targets
    assert config["mate_num_obstacles"] == n_obstacles
    assert config["t_max"] == 500_000
    assert config["name"] == alg


def test_contexts_and_projection():
    config = build_config("mate_4v8_9", "belief_rac")
    assert config["n_contexts"] == 10
    assert config["belief_projection_dim"] == 16
    assert config["agent"] == build_config("mate_4v8_9", "iql")["agent"]


@pytest.mark.parametrize("alg", ABLATIONS)
def test_ablation_changes_only_its_component(alg):
    full = build_config("mate_4v8_9", "belief_rac")
    ablation = build_config("mate_4v8_9", alg)
    changed = {k for k in full if full[k] != ablation[k]} - {"name"}
    assert set(ablation) == set(full)
    assert changed <= set(ABLATIONS[alg])
    for key, value in ABLATIONS[alg].items():
        assert ablation[key] == value
