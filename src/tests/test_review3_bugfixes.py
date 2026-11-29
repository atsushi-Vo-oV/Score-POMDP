"""Regression tests for the bugs confirmed in the third program review (2026-11-29).

Reviewers: Astra, Neon and Fable worked independently; every test names who reported the bug.
"""

from __future__ import annotations

import torch

from sb_pomdp.config import load_config
from sb_pomdp.envs import make_model_env
from sb_pomdp.future_prediction import (
    FuturePrediction,
    FuturePredictionSettings,
    score_future_prediction,
)
from sb_pomdp.initialization import initialize_model
from sb_pomdp.train import model_for_environment

LIGHT_V2_TPS = "config/trysvgdlight2_tps_tf-svgd-hkfprsi64.json"
SMALL_SCORE_MODEL = {
    "model.d_model": 8,
    "model.num_heads": 2,
    "model.transformer_ff_dim": 16,
    "model.policy_hidden": [8],
    "model.num_particles": 4,
    "model.langevin_steps": 2,
    "model.future_prediction_hidden": [8],
    "model.future_prediction_components": 2,
}


def _small_light_v2(overrides: dict | None = None):
    """A small light v2 score model (uniform proposal and start, no anchor, SVGD, direct score)."""

    torch.manual_seed(0)
    config = load_config(LIGHT_V2_TPS).with_overrides({**SMALL_SCORE_MODEL, **(overrides or {})})
    model_config = config["model"]
    environment = make_model_env(
        "mountain_hike", config.environment_for_task("mountain_hike"), 0, model_config
    )
    model = model_for_environment(environment, model_config, torch.device("cpu"))
    return model, model_config, environment


# --- FuturePrediction.freeze_belief thawed model.freeze_modules (Astra, Neon, Fable) ---------------


def _future(model: torch.nn.Module) -> FuturePrediction:
    settings = FuturePredictionSettings(1, 1, 1e-3, (4,), 2, 0.02, "stored", True, 16, True)
    return FuturePrediction(
        model, settings, kind="features", input_dim=2, action_feature_dim=1, observation_dim=2,
        belief_parameters=list(model.parameters()), seed=0, device=torch.device("cpu"),
    )


def test_auxiliary_freeze_restores_permanent_freezes_and_is_idempotent():
    model = torch.nn.Linear(2, 2)
    model.bias.requires_grad_(False)  # initialize_model(freeze_modules=...) runs first
    future = _future(model)
    future.freeze_belief(False)  # an unmatched restore is harmless
    assert model.weight.requires_grad and not model.bias.requires_grad
    for _ in range(2):
        future.freeze_belief(True)
        future.freeze_belief(True)  # idempotent: the second call must not record "all frozen"
        assert not any(p.requires_grad for p in model.parameters())
        future.freeze_belief(False)
        assert model.weight.requires_grad and not model.bias.requires_grad
    # the auxiliary loss then leaves the permanently frozen parameter untouched
    before = model.bias.detach().clone()
    observations = torch.randn(4, 1, 2)
    future.train_on(lambda: (model(observations), None), observations=observations,
                    previous_actions=torch.zeros(4, 1, 1), episode_starts=torch.zeros(4, 1, dtype=torch.bool))
    assert torch.equal(before, model.bias)
    assert model.weight.grad is not None


def test_score_model_freeze_modules_survive_the_ppo_phase_freeze():
    model, model_config, environment = _small_light_v2({"model.freeze_modules": ["belief.initial_energy"]})
    initialize_model(model, model_config, resume=False)
    future = score_future_prediction(
        model, model_config, action_feature_dim=environment.action_spec.feature_dim,
        observation_dim=environment.observation_dim, seed=0, device=torch.device("cpu"),
    )
    assert future is not None
    future.freeze_belief(True)
    future.freeze_belief(False)
    assert not any(p.requires_grad for p in model.belief.initial_energy.parameters())
    assert all(p.requires_grad for p in model.belief.observation_energy.parameters())
