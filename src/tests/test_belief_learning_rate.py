"""ppo.belief_learning_rate: the score belief and its prediction head at their own rate (opt-in)."""

from __future__ import annotations

import pytest
import torch

from sb_pomdp.config import ConfigError, load_config
from sb_pomdp.envs import make_env
from sb_pomdp.train import build_optimizer, model_for_environment

HIKE = {"horizon": 20, "observation_noise_std": 3.0}


def _model():
    config = load_config("config/local.json").to_dict()
    torch.manual_seed(0)
    return model_for_environment(make_env("mountain_hike", HIKE, seed=0), config["model"], torch.device("cpu")), config["ppo"]


def test_default_is_one_group() -> None:
    model, ppo = _model()
    assert ppo["belief_learning_rate"] is None
    optimizer = build_optimizer(model, ppo)
    assert len(optimizer.param_groups) == 1


def test_belief_parameters_get_their_own_rate() -> None:
    model, ppo = _model()
    optimizer = build_optimizer(model, dict(ppo, learning_rate=1e-3, belief_learning_rate=2.5e-4))
    by_id = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
    names = dict(model.named_parameters())
    belief = [n for n in names if n.startswith("belief.")]
    others = [n for n in names if not n.startswith(("belief.", "prediction_predictor."))]
    assert belief and others
    assert all(by_id[id(names[n])] == 2.5e-4 for n in belief if names[n].requires_grad)
    assert all(by_id[id(names[n])] == 1e-3 for n in others if names[n].requires_grad and id(names[n]) in by_id)
    assert sum(len(g["params"]) for g in optimizer.param_groups) == sum(p.requires_grad for p in model.parameters())


def test_invalid_rate_is_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({"ppo.belief_learning_rate": 0.0})
