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
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({"model.gaussian_squashed_entropy": "yes"})


def test_squashed_entropy_matches_monte_carlo_and_penalizes_saturation() -> None:
    policy = TanhGaussianPolicy(3, [-1.0, -2.0], [1.0, 2.0], [8])
    assert policy.squashed_entropy is False
    configure_gaussian_std(
        policy,
        {"gaussian_std_mode": "parameter", "gaussian_log_std_init": -0.3, "gaussian_squashed_entropy": True},
    )
    assert policy.squashed_entropy is True
    condition = torch.randn(6, 3)
    dist = policy.distribution(condition)
    _, ent_quad = policy.log_prob(condition, pre_tanh_action=dist.base_dist.loc)
    torch.manual_seed(0)
    z = dist.base_dist.rsample((4000,))
    log_jac = (policy.action_scale.log() + 2.0 * (torch.log(torch.tensor(2.0)) - z - torch.nn.functional.softplus(-2.0 * z))).sum(dim=-1)
    ent_mc = dist.entropy() + log_jac.mean(dim=0)
    assert torch.allclose(ent_quad, ent_mc, atol=0.03)
    # Increasing |mean| reduces squashed entropy (unlike pre-tanh Normal.entropy()).
    with torch.no_grad():
        for layer in policy.parameter_network.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.weight.zero_()
                layer.bias.zero_()
    c0 = torch.zeros(1, 3)
    _, ent_zero = policy.log_prob(c0, pre_tanh_action=torch.zeros(1, 2))
    last_linear = [m for m in policy.parameter_network.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last_linear.bias[:2].fill_(3.0)
    _, ent_sat = policy.log_prob(c0, pre_tanh_action=torch.zeros(1, 2))
    assert float(ent_sat) < float(ent_zero) - 2.0
    ent_sat.sum().backward()
    assert last_linear.bias.grad is not None and float(last_linear.bias.grad[0]) < 0.0
