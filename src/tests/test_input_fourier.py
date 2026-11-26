"""model.input_fourier_frequencies: standardised inputs plus sine / cosine features (opt-in, every task alike)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sb_pomdp.config import ConfigError, load_config
from sb_pomdp.envs import FourierObservationEnv, fourier_encode, make_env, make_model_env
from sb_pomdp.train import model_for_environment
from sb_pomdp.train_baselines import _make_model

HIKE = {"horizon": 20, "observation_noise_std": 3.0}


def test_empty_list_returns_the_plain_environment() -> None:
    env = make_model_env("mountain_hike", HIKE, 0, {"input_fourier_frequencies": []})
    assert not isinstance(env, FourierObservationEnv)
    plain, _ = make_env("mountain_hike", HIKE, seed=3).reset(seed=3)
    same, _ = make_model_env("mountain_hike", HIKE, 3, {}).reset(seed=3)
    assert np.array_equal(plain, same)


def test_wrapper_encodes_observations_and_true_state() -> None:
    env = make_model_env("mountain_hike", HIKE, 0, {"input_fourier_frequencies": [1, 2, 4]})
    assert isinstance(env, FourierObservationEnv)
    assert env.observation_dim == 2 * 7 and env.oracle_dim == 2 * 7
    observation, _ = env.reset(seed=5)
    assert observation.shape == (14,) and np.isfinite(observation).all()
    raw, _ = make_env("mountain_hike", HIKE, seed=0).reset(seed=5)
    expected = fourier_encode(raw, env._obs_mean, env._obs_std, [1, 2, 4])
    assert np.allclose(observation, expected)
    step = env.step(np.zeros(2, dtype=np.float32))
    assert step[0].shape == (14,)
    assert env.oracle_features().shape == (14,)
    assert env.action_spec is env._environment.action_spec            # everything else is delegated


def test_statistics_are_shared_and_deterministic() -> None:
    a = make_model_env("mountain_hike", HIKE, 1, {"input_fourier_frequencies": [1]})
    b = make_model_env("mountain_hike", HIKE, 2, {"input_fourier_frequencies": [1]})
    assert np.array_equal(a._obs_mean, b._obs_mean) and np.array_equal(a._obs_std, b._obs_std)
    sin_cos = fourier_encode(np.array([0.0]), np.array([0.0]), np.array([1.0]), [1, 3])
    assert np.allclose(sin_cos, [0.0, 0.0, 0.0, 1.0, 1.0])


@pytest.mark.parametrize("method", ["oracle_state", "gru", "observation_mlp"])
def test_baselines_build_on_the_encoded_widths(method: str) -> None:
    config = load_config("config/local.json").to_dict()
    model_config = dict(config["model"], continuous_policy_kind="gaussian", input_fourier_frequencies=[1, 2])
    env = make_model_env("mountain_hike", HIKE, 0, model_config)
    model = _make_model(env, method, model_config, config["comparison"], torch.device("cpu"))
    assert sum(p.numel() for p in model.parameters()) > 0


def test_score_model_builds_on_the_encoded_widths() -> None:
    config = load_config("config/local.json").to_dict()
    model_config = dict(config["model"], input_fourier_frequencies=[1, 2])
    env = make_model_env("mountain_hike", HIKE, 0, model_config)
    model = model_for_environment(env, model_config, torch.device("cpu"))
    assert sum(p.numel() for p in model.parameters()) > 0


def test_invalid_frequencies_are_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({"model.input_fourier_frequencies": [0]})
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({"model.input_fourier_frequencies": "1,2"})
