"""model.input_previous_reward: the reward of the previous step as one more observation entry (opt-in, every task alike)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from sb_pomdp.artifacts import SeedArtifacts
from sb_pomdp.config import ConfigError, load_config
from sb_pomdp.envs import PreviousRewardEnv, _reward_statistics, make_env, make_model_env
from sb_pomdp.train import model_for_environment, train_single
from sb_pomdp.train_baselines import _make_model, train_baseline_single

HIKE = {"horizon": 20, "observation_noise_std": 3.0}


def test_default_returns_the_plain_environment() -> None:
    env = make_model_env("mountain_hike", HIKE, 3, {})
    assert not isinstance(env, PreviousRewardEnv)
    off = make_model_env("mountain_hike", HIKE, 3, {"input_previous_reward": False})
    assert not isinstance(off, PreviousRewardEnv)


def test_observation_ends_with_the_standardised_previous_reward() -> None:
    env = make_model_env("mountain_hike", HIKE, 0, {"input_previous_reward": True})
    plain = make_env("mountain_hike", HIKE, seed=0)
    assert isinstance(env, PreviousRewardEnv)
    assert env.observation_dim == plain.observation_dim + 1 and env.oracle_dim == plain.oracle_dim
    mean, std = _reward_statistics("mountain_hike", HIKE)
    assert std > 0
    first, _ = env.reset(seed=5)
    raw, _ = plain.reset(seed=5)
    assert first.shape == (plain.observation_dim + 1,) and first[-1] == 0.0
    assert np.allclose(first[:-1], raw)
    action = np.array([0.3, -0.2], dtype=np.float32)
    observation, reward, terminated, truncated, _ = env.step(action)
    raw_observation, raw_reward, *_ = plain.step(action)
    assert reward == raw_reward                                          # the training reward is untouched
    assert np.allclose(observation[:-1], raw_observation)
    assert observation[-1] == pytest.approx((raw_reward - mean) / std, rel=1e-5)
    assert np.array_equal(env.oracle_features(), plain.oracle_features())
    assert env.action_spec is env._environment.action_spec              # everything else is delegated


def test_combines_with_fourier_features() -> None:
    env = make_model_env("mountain_hike", HIKE, 0, {"input_fourier_frequencies": [1, 2, 4], "input_previous_reward": True})
    assert env.observation_dim == 2 * 7 + 1
    observation, _ = env.reset(seed=1)
    assert observation.shape == (15,)


def test_invalid_value_is_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({"model.input_previous_reward": 1})


@pytest.mark.parametrize("method", ["gru", "particle_filter", "observation_mlp", "oracle_state"])
def test_baselines_build_on_the_wider_observation(method: str) -> None:
    config = load_config("config/local.json").to_dict()
    model_config = dict(config["model"], continuous_policy_kind="gaussian", input_previous_reward=True)
    env = make_model_env("mountain_hike", HIKE, 0, model_config)
    model = _make_model(env, method, model_config, config["comparison"], torch.device("cpu"))
    assert sum(p.numel() for p in model.parameters()) > 0


def _short(tmp_path: Path, **extra):
    return load_config("config/local.json").with_overrides(
        {
            "experiment.output_dir": str(tmp_path / "unused"),
            "experiment.eval_interval_updates": 999,
            "experiment.checkpoint_interval_updates": 999,
            "environment.tasks.masked_cartpole.horizon": 8,
            "model.input_previous_reward": True,
            "model.num_particles": 2,
            "model.energy_hidden": [4],
            "model.d_model": 4,
            "model.num_heads": 1,
            "model.transformer_ff_dim": 8,
            "model.policy_hidden": [4],
            "model.diffusion_steps": 1,
            "comparison.gru_encoder_hidden": [4],
            "comparison.gru_hidden_dim": 4,
            "comparison.pf_hidden": [4],
            "comparison.pf_particle_dim": 3,
            "ppo.total_steps": 8,
            "ppo.num_envs": 1,
            "ppo.rollout_steps": 4,
            "ppo.epochs": 1,
            "ppo.minibatch_size": 4,
            "ppo.sequence_microbatch_size": 4,
            **extra,
        }
    )


@pytest.mark.parametrize("method", ["gru", "particle_filter"])
def test_recurrent_baselines_train_with_the_previous_reward(tmp_path: Path, method: str) -> None:
    artifacts = SeedArtifacts(path=tmp_path / method, task="masked_cartpole", seed=3, method=method)
    (tmp_path / method).mkdir()
    train_baseline_single(
        _short(tmp_path), method=method, task="masked_cartpole", seed=3, artifacts=artifacts, verbose=False,
        evaluate_at_end=True, result_dir=f"{method}/masked_cartpole/seed_003",
    )
    payload = torch.load(artifacts.checkpoint_path(tag="latest", create_parent=False), map_location="cpu", weights_only=False)
    assert all(torch.isfinite(v).all() for v in payload["model"].values() if torch.is_tensor(v) and v.is_floating_point())


def test_score_model_trains_with_the_previous_reward(tmp_path: Path) -> None:
    config = _short(tmp_path)
    env = make_model_env("masked_cartpole", config.environment_for_task("masked_cartpole"), 0, config.to_dict()["model"])
    model = model_for_environment(env, config.to_dict()["model"], torch.device("cpu"))
    assert sum(p.numel() for p in model.parameters()) > 0
    (tmp_path / "score").mkdir()
    artifacts = SeedArtifacts(path=tmp_path / "score", task="masked_cartpole", seed=3)
    train_single(config, task="masked_cartpole", seed=3, artifacts=artifacts, verbose=False, evaluate_at_end=True)


def test_normalized_observations_are_standardised_and_come_before_the_reward() -> None:
    from sb_pomdp.envs import NormalizedObservationEnv, _fourier_statistics

    plain = make_env("mountain_hike", HIKE, seed=0)
    env = make_model_env("mountain_hike", HIKE, 0, {"input_normalize_observations": True, "input_previous_reward": True})
    assert isinstance(env._environment, NormalizedObservationEnv) and env.observation_dim == plain.observation_dim + 1
    mean, std, _, _ = _fourier_statistics("mountain_hike", HIKE)
    first, _ = env.reset(seed=5)
    raw, _ = plain.reset(seed=5)
    assert np.allclose(first[:-1], (raw - mean) / std, atol=1e-5) and first[-1] == 0.0
    assert not isinstance(make_model_env("mountain_hike", HIKE, 0, {}), NormalizedObservationEnv)
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides(
            {"model.input_normalize_observations": True, "model.input_fourier_frequencies": [1]})
