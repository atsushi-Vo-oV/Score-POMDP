"""model.gaussian_std_mode: condition-independent learned log standard deviation (opt-in)."""

from __future__ import annotations

import pytest
import torch

from sb_pomdp.config import ConfigError, load_config
from sb_pomdp.envs import make_env
from sb_pomdp.policies import TanhGaussianPolicy, configure_gaussian_std
from sb_pomdp.train import model_for_environment
from sb_pomdp.train_baselines import _make_model


def _policies(model):
    return [m for m in model.modules() if isinstance(m, TanhGaussianPolicy)]


def test_default_is_the_network_output() -> None:
    policy = TanhGaussianPolicy(3, [-1.0, -1.0], [1.0, 1.0], [8])
    assert policy.log_std is None
    condition = torch.randn(5, 3)
    raw = policy.parameter_network(condition).chunk(2, dim=-1)[1]
    assert torch.allclose(policy.distribution(condition).base_dist.scale, raw.clamp(-5, 2).exp())


def test_parameter_mode_is_condition_independent_and_learned() -> None:
    policy = TanhGaussianPolicy(3, [-1.0, -1.0], [1.0, 1.0], [8])
    configure_gaussian_std(policy, {"gaussian_std_mode": "parameter", "gaussian_log_std_init": -0.5})
    scale = policy.distribution(torch.randn(7, 3)).base_dist.scale
    assert torch.allclose(scale, torch.full_like(scale, float(torch.tensor(-0.5).exp())))
    loss = policy.log_prob(torch.randn(4, 3), pre_tanh_action=torch.randn(4, 2))[0].sum()
    loss.backward()
    assert policy.log_std.grad is not None and torch.isfinite(policy.log_std.grad).all()


def test_network_mode_leaves_models_unchanged() -> None:
    config = load_config("config/local.json").to_dict()
    assert config["model"]["gaussian_std_mode"] == "network"
    env = make_env("mountain_hike", config["environment"]["tasks"].get("mountain_hike", {}), seed=0)
    model_config = dict(config["model"], continuous_policy_kind="gaussian")
    torch.manual_seed(0)
    plain = model_for_environment(env, model_config, torch.device("cpu"))
    assert all(p.log_std is None for p in _policies(plain))


@pytest.mark.parametrize("method", ["gru", "oracle_state", "particle_filter"])
def test_parameter_mode_reaches_the_baselines(method: str) -> None:
    config = load_config("config/local.json").to_dict()
    env = make_env("mountain_hike", config["environment"]["tasks"].get("mountain_hike", {}), seed=0)
    model_config = dict(config["model"], continuous_policy_kind="gaussian", gaussian_std_mode="parameter", gaussian_log_std_init=0.0)
    model = _make_model(env, method, model_config, config["comparison"], torch.device("cpu"))
    policies = _policies(model)
    assert policies and all(p.log_std is not None for p in policies)
    assert any(name.endswith("log_std") for name, _ in model.named_parameters())


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({"model.gaussian_std_mode": "fixed"})
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({"model.gaussian_log_std_init": 3.0})
