"""Regression tests for the bugs confirmed in the third program review (2026-11-29).

Reviewers: Astra, Neon and Fable worked independently; every test names who reported the bug.
"""

from __future__ import annotations

import numpy as np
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


# --- the deterministic particle filter's read-out (feature_net) was frozen as belief (Astra, Neon, Fable) --


def _deterministic_pf():
    from sb_pomdp.baselines import ParticleFilterActorCritic

    torch.manual_seed(0)
    return ParticleFilterActorCritic(
        3, action_kind="continuous", num_particles=3, particle_dim=2, hidden_dims=[4],
        policy_condition_dim=4, head_hidden_dims=[4], action_low=[-1.0], action_high=[1.0],
        variant="deterministic",
    )


def test_deterministic_pf_readout_is_not_a_belief_parameter():
    from sb_pomdp.future_prediction import recurrent_belief_parameters

    model = _deterministic_pf()
    chosen = {id(p) for p in recurrent_belief_parameters(model)}
    names = {name: id(p) in chosen for name, p in model.named_parameters()}
    assert any(flag for name, flag in names.items() if name.startswith("transition_net."))
    assert any(name.startswith("feature_net.") for name in names)
    assert not any(flag for name, flag in names.items() if name.startswith("feature_net."))


def test_deterministic_pf_readout_trains_while_ppo_freezes_the_belief():
    from sb_pomdp.future_prediction import recurrent_future_prediction

    model = _deterministic_pf()
    settings = load_config("config/local.json").with_overrides({
        "model.future_prediction_steps": 1, "model.future_prediction_max_lead": 2,
        "model.future_prediction_hidden": [4], "model.future_prediction_components": 2,
    })["model"]
    future = recurrent_future_prediction(
        model, settings, action_feature_dim=1, observation_dim=2, seed=1, device=torch.device("cpu")
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    future.freeze_belief(True)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    output, _ = model.encode_sequence(
        torch.randn(2, 1, 3), model.initial_hidden(1), torch.tensor([[True], [False]])
    )
    output.square().sum().backward()
    optimizer.step()
    after = dict(model.named_parameters())
    assert any(not torch.equal(v, after[n]) for n, v in before.items() if n.startswith("feature_net."))
    assert all(torch.equal(v, after[n]) for n, v in before.items() if n.startswith("transition_net."))
    future.freeze_belief(False)
    assert all(p.requires_grad for p in model.parameters())


# --- observation / reward wrappers recursed forever in copy.deepcopy (Astra; reproduced by Fable) ----------


import copy  # noqa: E402

import pytest  # noqa: E402

TPS_ENVIRONMENT = {"horizon": 5, "observation_noise_std": 3.0, "teleport_probability": 0.03,
                   "observation_symmetry": "abs"}


@pytest.mark.parametrize("inputs", [
    {"input_previous_reward": True},
    {"input_normalize_observations": True},
    {"input_fourier_frequencies": [1], "input_previous_reward": True},
])
def test_encoded_environments_can_be_deep_copied(inputs):
    environment = make_model_env("mountain_hike", TPS_ENVIRONMENT, 1, inputs)
    environment.reset(seed=1)
    clone = copy.deepcopy(environment)  # P3O resampling clones the environments
    assert clone.observation_dim == environment.observation_dim
    left, right = environment.step([0.1, -0.1]), clone.step([0.1, -0.1])
    assert (left[0] == right[0]).all()
    assert left[1:4] == right[1:4]
    assert clone._environment is not environment._environment


# --- a step both terminated and truncated got a value bootstrap (Astra) -----------------------------------


def test_termination_takes_precedence_over_truncation():
    from sb_pomdp.train import truncated_step_indices

    infos = [{"terminated": True, "truncated": True}, {"terminated": False, "truncated": True},
             {"truncated": False}, {"truncated": True}]
    assert truncated_step_indices(infos) == [1, 3]


# --- non-finite model.initial_score_prior / ppo.belief_learning_rate passed validation (Astra) -----------


@pytest.mark.parametrize("key", ["ppo.belief_learning_rate", "model.initial_score_prior"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_optional_numeric_settings_reject_nonfinite(key, bad):
    from sb_pomdp.config import ConfigError

    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({key: bad})


@pytest.mark.parametrize(("key", "bad"), [("ppo.belief_learning_rate", 0.0), ("ppo.belief_learning_rate", True),
                                          ("model.initial_score_prior", -1.0), ("model.initial_score_prior", "1")])
def test_optional_numeric_settings_keep_rejecting_bad_values(key, bad):
    from sb_pomdp.config import ConfigError

    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({key: bad})
    load_config("config/local.json").with_overrides({"ppo.belief_learning_rate": None,
                                                     "model.initial_score_prior": 0.0})


# --- TD3 trained and evaluated without the model's input encodings (Astra) --------------------------------


@pytest.mark.parametrize("features", [
    {"model.input_normalize_observations": True},
    {"model.input_fourier_frequencies": [1]},
])
def test_td3_observation_features_reach_training_and_evaluation(tmp_path, monkeypatch, features):
    import numpy as np

    from sb_pomdp import td3
    from sb_pomdp.artifacts import SeedArtifacts

    config = load_config("config/trysvgdtd3_tps_base.json").with_overrides({
        "experiment.device": "cpu", "experiment.eval_episodes": 1,
        "experiment.eval_interval_updates": 1,
        "environment.tasks.mountain_hike.horizon": 4,
        "model.input_previous_reward": True,
        "model.prediction_pretrain_steps": 0, "model.prediction_interval_updates": 0,
        "model.prediction_phase_updates": 0,
        "ppo.num_envs": 1, "ppo.rollout_steps": 4, "ppo.total_steps": 4,
        "ppo.minibatch_size": 4, "ppo.sequence_microbatch_size": 4,
        "ppo.td3_gradient_steps": 1, "ppo.td3_batch_sequences": 1,
        "ppo.td3_sequence_length": 2,
        "comparison.gru_hidden_dim": 4, "comparison.gru_encoder_hidden": [4],
        **features,
    })
    expected = make_model_env("mountain_hike", config.environment_for_task("mountain_hike"),
                              0, config["model"]).observation_dim
    seen = []
    original = td3.BeliefAdapter.step

    def record(self, state, observation, previous_action, initial, seeds, **kwargs):
        assert observation.shape[-1] == expected
        seen.append(observation.detach().clone())
        return original(self, state, observation, previous_action, initial, seeds, **kwargs)

    monkeypatch.setattr(td3.BeliefAdapter, "step", record)
    artifacts = SeedArtifacts(path=tmp_path, task="mountain_hike", seed=10, method="gru")
    result = td3.train_td3_single(config, method="gru", task="mountain_hike", seed=10,
                                  artifacts=artifacts, result_dir=str(tmp_path), verbose=False)
    assert result["status"] == "completed"
    assert np.isfinite(result["evaluation_return_mean"])
    assert len(seen) >= 12  # four collection steps and two four-step evaluations, plus replay
    assert any(bool((row[..., -1] != 0).any()) for row in seen)  # the previous reward reaches the model


# --- a GRU / RNN episode start kept a NaN / inf hidden state (Astra, Neon) --------------------------------


@pytest.mark.parametrize("cell", ["gru", "rnn"])
@pytest.mark.parametrize("mode", ["full", "tbptt_1"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_episode_reset_discards_nonfinite_hidden(cell, mode, bad):
    from sb_pomdp.baselines import GRUActorCritic

    torch.manual_seed(0)
    model = GRUActorCritic(3, action_kind="continuous", hidden_dims=[4], recurrent_hidden_dim=3,
                           recurrent_layers=2, recurrent_cell=cell, action_low=[-1.0], action_high=[1.0])
    clean = torch.randn(2, 2, 3)
    clean[:, 0] = 0.0
    dirty = clean.clone()
    dirty[:, 0] = bad
    dirty.requires_grad_(True)
    observations = torch.randn(3, 2, 3)
    starts = torch.tensor([[True, False], [False, False], [False, False]])
    reference = model.encode_sequence(observations, clean, starts, temporal_gradient_mode=mode)
    actual = model.encode_sequence(observations, dirty, starts, temporal_gradient_mode=mode)
    for result, expected in zip(actual, reference):
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    actual[0].square().sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    if mode == "full":
        assert torch.equal(dirty.grad[:, 0], torch.zeros_like(dirty.grad[:, 0]))


# --- transformer / Deep Sets encoders crashed on scores=None with use_scores=False (Astra, Neon) ----------


def _encoder(kind, use_scores):
    from sb_pomdp.networks import AlphaPoolBeliefEncoder, BeliefSetEncoder, DeepSetsBeliefEncoder

    common = dict(state_dim=2, d_model=8, feedforward_dim=16, use_scores=use_scores)
    if kind == "transformer":
        return BeliefSetEncoder(**common, num_heads=2, num_layers=1, dropout=0.0)
    if kind == "deepsets":
        return DeepSetsBeliefEncoder(**common, dropout=0.0)
    return AlphaPoolBeliefEncoder(**common)


@pytest.mark.parametrize("kind", ["transformer", "deepsets", "alpha"])
def test_particle_only_encoder_accepts_absent_scores(kind):
    torch.manual_seed(17)
    model = _encoder(kind, False)
    particles = torch.randn(3, 4, 2, requires_grad=True)
    absent = model(particles, None)  # need_scores=False hands the encoder scores=None
    present = model(particles, torch.randn_like(particles))
    torch.testing.assert_close(absent, present, rtol=0, atol=0)
    absent.square().sum().backward()
    assert particles.grad is not None and torch.isfinite(particles.grad).all()


@pytest.mark.parametrize("kind", ["transformer", "deepsets", "alpha"])
def test_score_encoder_reports_missing_or_misshapen_scores(kind):
    with pytest.raises(ValueError, match="scores are required"):
        _encoder(kind, True)(torch.randn(3, 4, 2), None)
    for use_scores in (False, True):
        with pytest.raises(ValueError, match="scores must have shape"):
            _encoder(kind, use_scores)(torch.randn(3, 4, 2), torch.randn(3, 4, 1))


# --- DPFRL with soft_alpha = 1 produced 0 / 0 for a uniform draw of exactly 0 (Astra, Neon) ---------------


def _dpfrl(alpha):
    from sb_pomdp.baselines import ParticleFilterActorCritic

    torch.manual_seed(0)
    return ParticleFilterActorCritic(
        3, action_kind="continuous", num_particles=6, particle_dim=4, hidden_dims=[8, 8], soft_alpha=alpha,
        policy_condition_dim=8, head_hidden_dims=[8], continuous_policy_kind="gaussian",
        action_low=[-1.0], action_high=[1.0], variant="dpfrl", mgf_features=4,
    )


@pytest.mark.parametrize("alpha", [1.0, 0.9])
def test_zero_uniform_does_not_select_a_zero_mass_ancestor(alpha):
    model = _dpfrl(alpha)
    # the leading weights underflow to exactly 0; the noise part of the input (normals, uniforms) is 0
    model.particle_observation_compatibility = lambda p, e: p.new_zeros(p.shape[:2])
    particles = torch.randn(1, 6, 4)
    log_weights = torch.tensor([[-1000.0, -1000.0, 0.0, -1000.0, -1000.0, -1000.0]])
    condition, resampled, updated = model._filter_step(
        torch.zeros(1, model.observation_dim), particles, log_weights, torch.tensor([False])
    )
    assert torch.isfinite(condition).all() and torch.isfinite(resampled).all()
    assert torch.isfinite(updated).all()
    torch.testing.assert_close(updated.exp(), torch.full((1, 6), 1.0 / 6))
    condition.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_dpfrl_resampling_is_unchanged_for_positive_draws_and_soft_alpha_below_one():
    """PF v3 (soft_alpha = 0.9): the ancestors equal the plain searchsorted of the unclamped draws."""

    model = _dpfrl(0.9)
    torch.manual_seed(3)
    batch = 32
    noise = torch.cat([model.draw_noise(batch) for _ in range(4)])
    noise[:3, -6:] = 0.0  # include exact zeros
    inputs = torch.cat((torch.randn(noise.shape[0], 3), noise), dim=-1)
    particles = torch.randn(noise.shape[0], 6, 4)
    log_weights = torch.log_softmax(torch.randn(noise.shape[0], 6) * 3.0, dim=-1)
    captured = {}
    original = torch.searchsorted

    def spy(sorted_sequence, values, **kwargs):
        captured["ancestors"] = original(sorted_sequence, values, **kwargs)
        captured["reference"] = original(sorted_sequence, noise[:, -6:].clamp(max=1.0 - 1e-6).contiguous())
        return captured["ancestors"]

    torch.searchsorted = spy
    try:
        model._filter_step(inputs, particles, log_weights, torch.zeros(noise.shape[0], dtype=torch.bool))
    finally:
        torch.searchsorted = original
    assert torch.equal(captured["ancestors"], captured["reference"])


# --- the baseline trainer ignored ppo.belief_learning_rate and ppo.weight_decay (Astra, Neon) -------------


def _gru():
    from sb_pomdp.baselines import GRUActorCritic

    torch.manual_seed(0)
    return GRUActorCritic(3, action_kind="continuous", hidden_dims=[4], recurrent_hidden_dim=3,
                          policy_condition_dim=4, head_hidden_dims=[4], action_low=[-1.0], action_high=[1.0])


@pytest.mark.parametrize("kind", ["gru", "pf"])
def test_baseline_optimizer_separates_the_belief_rate_and_decays(kind):
    from sb_pomdp.future_prediction import recurrent_belief_parameters
    from sb_pomdp.train_baselines import build_baseline_optimizer

    model = _gru() if kind == "gru" else _deterministic_pf()
    optimizer = build_baseline_optimizer(
        model, {"learning_rate": 0.01, "belief_learning_rate": 0.002, "weight_decay": 0.1}
    )
    assert isinstance(optimizer, torch.optim.AdamW)
    belief = {id(p) for p in recurrent_belief_parameters(model)}
    rates = {id(p): group["lr"] for group in optimizer.param_groups for p in group["params"]}
    assert set(rates) == {id(p) for p in model.parameters()}
    for name, parameter in model.named_parameters():
        assert rates[id(parameter)] == (0.002 if id(parameter) in belief else 0.01), name
        if name.startswith(("heads.", "condition_projection.", "feature_net.")):
            assert rates[id(parameter)] == 0.01
    assert all(group["weight_decay"] == 0.1 for group in optimizer.param_groups)


def test_baseline_optimizer_default_is_the_original_single_group_adam():
    from sb_pomdp.train_baselines import build_baseline_optimizer

    model = _gru()
    optimizer = build_baseline_optimizer(model, {"learning_rate": 0.01, "belief_learning_rate": None})
    original = torch.optim.Adam(model.parameters(), lr=0.01, eps=1e-5)
    assert type(optimizer) is torch.optim.Adam
    assert optimizer.state_dict() == original.state_dict()


def test_baseline_trainer_applies_the_belief_rate_and_resumes_older_checkpoints(tmp_path, monkeypatch):
    from sb_pomdp import train_baselines
    from sb_pomdp.artifacts import SeedArtifacts

    config = load_config("config/local.json").with_overrides({
        "experiment.output_dir": str(tmp_path / "unused"), "experiment.eval_episodes": 1,
        "experiment.eval_interval_updates": 999, "experiment.checkpoint_interval_updates": 999,
        "environment.tasks.masked_cartpole.horizon": 3, "model.d_model": 4, "model.policy_hidden": [4],
        "comparison.gru_encoder_hidden": [4], "comparison.gru_hidden_dim": 4,
        "ppo.total_steps": 8, "ppo.num_envs": 1, "ppo.rollout_steps": 4, "ppo.epochs": 1,
        "ppo.minibatch_size": 4, "ppo.sequence_microbatch_size": 4,
        "ppo.learning_rate": 0.001, "ppo.belief_learning_rate": 0.00025,
    })

    def train(path, **keywords):
        path.mkdir(parents=True)
        artifacts = SeedArtifacts(path=path, task="masked_cartpole", seed=3, method="gru")
        train_baselines.train_baseline_single(
            config, method="gru", task="masked_cartpole", seed=3, artifacts=artifacts, verbose=False,
            result_dir="gru/masked_cartpole/seed_003", **keywords,
        )
        latest = artifacts.checkpoint_path(tag="latest", create_parent=False)
        return latest, torch.load(latest, map_location="cpu", weights_only=False)

    _, fresh = train(tmp_path / "f", max_updates=1, evaluate_at_end=False)
    assert sorted(group["lr"] for group in fresh["optimizer"]["param_groups"]) == [0.00025, 0.001]

    # The optimizer of the code before this fix: one Adam group at ppo.learning_rate.
    fixed = train_baselines.build_baseline_optimizer
    with monkeypatch.context() as patch:
        patch.setattr(train_baselines, "build_baseline_optimizer",
                      lambda model, ppo, **_: torch.optim.Adam(
                          (p for p in model.parameters() if p.requires_grad), lr=float(ppo["learning_rate"]),
                          eps=1e-5))
        _, legacy_whole = train(tmp_path / "w", max_updates=2, evaluate_at_end=False)
        legacy_path, legacy = train(tmp_path / "l", segment_updates=1)
    assert train_baselines.build_baseline_optimizer is fixed
    assert len(legacy["optimizer"]["param_groups"]) == 1
    # Resuming that checkpoint keeps its single group, and continues exactly as before.
    _, resumed = train(tmp_path / "r", max_updates=2, resume_checkpoint=legacy_path, evaluate_at_end=False)
    assert len(resumed["optimizer"]["param_groups"]) == 1
    assert resumed["optimizer"]["param_groups"][0]["lr"] == 0.001
    for name, tensor in legacy_whole["model"].items():
        torch.testing.assert_close(tensor, resumed["model"][name], rtol=0, atol=0)


# --- P3O weighted ML: the policy term shrank with ppo.sequence_microbatch_size (Astra, Neon) --------------


def _wml_rollout(model, model_config, environment, steps=4, environments=4,
                 weights=(0.5, 0.25, 0.15, 0.10)):
    from sb_pomdp.buffer import BeliefReplayPrefix, RolloutBatch

    generator = torch.Generator().manual_seed(42)
    observation_dim = environment.observation_dim
    action_dim = environment.action_spec.feature_dim
    particles = int(model.belief.num_particles)
    state_dim = int(model.belief.state_dim)
    chain = int(model_config["langevin_steps"])
    initial = torch.zeros(steps, environments, dtype=torch.bool)
    initial[0] = True
    empty = BeliefReplayPrefix(
        observations=torch.zeros(0, observation_dim), previous_actions=torch.zeros(0, action_dim),
        initial=torch.zeros(0, dtype=torch.bool), ula_initial_noise=torch.zeros(0, particles, state_dim),
        ula_step_noises=torch.zeros(0, chain, particles, state_dim),
    )

    def normal(*shape):
        return torch.randn(*shape, generator=generator)

    return RolloutBatch(
        observations=normal(steps, environments, observation_dim),
        previous_particles=normal(steps, environments, particles, state_dim),
        previous_actions=normal(steps, environments, action_dim),
        initial=initial,
        particles=normal(steps, environments, particles, state_dim),
        ula_initial_noise=normal(steps, environments, particles, state_dim),
        ula_step_noises=normal(steps, environments, chain, particles, state_dim),
        actions=torch.tanh(normal(steps, environments, action_dim)),
        old_log_prob=normal(steps, environments),
        old_values=normal(steps, environments),
        rewards=normal(steps, environments),
        dones=torch.zeros(steps, environments, dtype=torch.bool),
        advantages=normal(steps, environments),
        returns=normal(steps, environments),
        diffusion_chains=None,
        pre_tanh_actions=normal(steps, environments, action_dim),
        belief_prefixes=(empty,) * environments,
        wml_weights=torch.tensor(weights),
    )


@pytest.mark.parametrize("minibatch_environments", [4, 2])
def test_p3o_wml_update_does_not_depend_on_the_microbatch_split(minibatch_environments):
    from sb_pomdp.ppo import update_ppo

    model, model_config, environment = _small_light_v2({"model.continuous_policy_kind": "gaussian"})
    rollout = _wml_rollout(model, model_config, environment)
    steps = rollout.rollout_shape[0]
    ppo = {"algorithm": "p3o_wml", "epochs": 1, "minibatch_size": steps * minibatch_environments,
           "clip_coef": 0.2, "value_coef": 0.5, "entropy_coef": 0.01, "max_grad_norm": 100.0,
           "normalize_advantage": True, "value_target_transform": "none"}
    results = []
    for microbatch_environments in (minibatch_environments, 1):
        copy_ = copy.deepcopy(model)
        optimizer = torch.optim.Adam(copy_.parameters(), lr=1e-3, eps=1e-5)
        metrics = update_ppo(copy_, optimizer, rollout, dict(model_config),
                             dict(ppo, sequence_microbatch_size=steps * microbatch_environments),
                             generator=torch.Generator().manual_seed(9))
        results.append((metrics, copy_))
    (whole, whole_model), (split, split_model) = results
    assert split.policy_loss == pytest.approx(whole.policy_loss, rel=1e-5, abs=1e-6)
    assert split.value_loss == pytest.approx(whole.value_loss, rel=1e-5, abs=1e-6)
    assert split.gradient_norm == pytest.approx(whole.gradient_norm, rel=1e-5, abs=1e-6)
    for left, right in zip(whole_model.parameters(), split_model.parameters()):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)


# --- observation / reward prediction losses changed with ppo.sequence_microbatch_size (Astra) -------------


def test_auxiliary_prediction_losses_do_not_depend_on_the_microbatch_split():
    import dataclasses

    from sb_pomdp.ppo import update_ppo

    model, model_config, environment = _small_light_v2({
        "model.continuous_policy_kind": "gaussian",
        "model.observation_prediction_coef": 1.0, "model.reward_prediction_coef": 1.0,
        "model.observation_predictor_hidden": [8], "model.reward_predictor_hidden": [8],
    })
    rollout = _wml_rollout(model, model_config, environment, steps=5)
    # episodes end at different times, so the environments have different numbers of valid steps
    dones = torch.tensor([[0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    initial = torch.cat((torch.ones(1, 4, dtype=torch.bool), dones[:-1]))
    rollout = dataclasses.replace(rollout, dones=dones, initial=initial, wml_weights=None)
    steps = rollout.rollout_shape[0]
    ppo = {"algorithm": "ppo", "epochs": 1, "minibatch_size": steps * 4, "clip_coef": 0.2,
           "value_coef": 0.5, "entropy_coef": 0.01, "max_grad_norm": 100.0,
           "normalize_advantage": True, "value_target_transform": "none"}
    results = []
    for microbatch_environments in (4, 1):
        copy_ = copy.deepcopy(model)
        optimizer = torch.optim.Adam(copy_.parameters(), lr=1e-3, eps=1e-5)
        metrics = update_ppo(copy_, optimizer, rollout, dict(model_config),
                             dict(ppo, sequence_microbatch_size=steps * microbatch_environments),
                             generator=torch.Generator().manual_seed(9))
        results.append((metrics, copy_))
    (whole, whole_model), (split, split_model) = results
    assert split.gradient_norm == pytest.approx(whole.gradient_norm, rel=1e-5, abs=1e-6)
    for left, right in zip(whole_model.parameters(), split_model.parameters()):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)


# --- an update whose minibatches all had non-finite gradients killed the run (Neon) -----------------------


SKIP_PPO = {"epochs": 1, "clip_coef": 0.2, "value_coef": 0.5, "entropy_coef": 0.01, "max_grad_norm": 1.0,
            "normalize_advantage": False, "value_target_transform": "none"}


def test_score_update_with_only_nonfinite_minibatches_skips_instead_of_raising():
    import dataclasses
    import math

    from sb_pomdp.ppo import update_ppo

    model, model_config, environment = _small_light_v2({"model.continuous_policy_kind": "gaussian"})
    rollout = _wml_rollout(model, model_config, environment, steps=2, environments=2, weights=(0.5, 0.5))
    rollout = dataclasses.replace(rollout, wml_weights=None, returns=torch.full((2, 2), float("nan")))
    before = {name: value.clone() for name, value in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics = update_ppo(model, optimizer, rollout, dict(model_config),
                         dict(SKIP_PPO, minibatch_size=4, sequence_microbatch_size=2))
    assert math.isnan(metrics.policy_loss) and math.isnan(metrics.gradient_norm)
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_baseline_updates_with_only_nonfinite_minibatches_skip_instead_of_raising():
    import math

    from sb_pomdp.baselines import GRUActorCritic, ObservationActorCritic
    from sb_pomdp.train_baselines import (
        BaselineRollout,
        RecurrentReplayPrefix,
        _update_feedforward,
        _update_recurrent,
    )

    steps, environments = 2, 2
    starts = torch.zeros(steps, environments, dtype=torch.bool)
    starts[0] = True
    rollout = BaselineRollout(
        inputs=torch.zeros(steps, environments, 3), actions=torch.zeros(steps, environments, dtype=torch.long),
        old_log_prob=torch.zeros(steps, environments), old_values=torch.zeros(steps, environments),
        rewards=torch.zeros(steps, environments), dones=torch.zeros(steps, environments, dtype=torch.bool),
        advantages=torch.zeros(steps, environments), returns=torch.full((steps, environments), float("nan")),
        episode_starts=starts, pre_tanh_actions=None, diffusion_chains=None, hidden_states=None,
        recurrent_prefixes=(RecurrentReplayPrefix(inputs=torch.zeros(0, 3),
                                                  episode_starts=torch.zeros(0, dtype=torch.bool)),) * environments,
    )
    ppo = dict(SKIP_PPO, minibatch_size=4, sequence_microbatch_size=4)
    feedforward = ObservationActorCritic(3, action_kind="discrete", hidden_dims=[8], discrete_actions=2)
    gru = GRUActorCritic(3, action_kind="discrete", hidden_dims=[8], recurrent_hidden_dim=8, discrete_actions=2)
    for model, update in (
        (feedforward, lambda m, o: _update_feedforward(m, o, rollout, ppo)),
        (gru, lambda m, o: _update_recurrent(m, o, rollout, {}, ppo, temporal_gradient_mode="tbptt_1")),
    ):
        before = {name: value.clone() for name, value in model.state_dict().items()}
        metrics = update(model, torch.optim.Adam(model.parameters(), lr=1e-3))
        assert math.isnan(metrics.policy_loss)
        for name, value in model.state_dict().items():
            assert torch.equal(value, before[name]), name


# --- the action-value critic averaged symlog(Q) instead of Q (Neon) ---------------------------------------


class _Constant(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer("values", torch.as_tensor(values, dtype=torch.float32))

    def forward(self, condition):
        return self.values.expand(condition.shape[0], -1)


class _HeadHolder:
    def __init__(self, head):
        self.action_value_head = head
        self.categorical_head = None


def _symlog_q(head_owner):
    """Q = (-100, 0) for the two actions (stored as symlog) under a uniform policy: E_pi Q = -50."""

    from sb_pomdp.value_transform import ValueTransform

    transform = ValueTransform("symlog")
    head_owner.action_value_head.network = _Constant(transform.to_target(torch.tensor([-100.0, 0.0])))
    head_owner.categorical_head = _Constant([0.0, 0.0])
    return transform


def test_expected_action_value_averages_raw_returns():
    from sb_pomdp.networks import ActionValueHead, expected_action_value
    from sb_pomdp.value_transform import ValueTransform

    head = ActionValueHead(condition_dim=4, hidden_dims=[], discrete_actions=2)
    transform = _symlog_q(_HeadHolder(head))
    expected = expected_action_value(head, torch.zeros(1, 4), categorical_logits=torch.zeros(1, 2),
                                     value_transform=transform)
    assert transform.to_raw(expected).item() == pytest.approx(-50.0, abs=1e-3)
    # the identity transform (and no transform) keep the plain mean
    plain = expected_action_value(head, torch.zeros(1, 4), categorical_logits=torch.zeros(1, 2))
    identity = expected_action_value(head, torch.zeros(1, 4), categorical_logits=torch.zeros(1, 2),
                                     value_transform=ValueTransform("none"))
    assert torch.equal(plain, identity)


def test_score_model_action_value_advantage_is_centred_in_raw_units():
    from sb_pomdp.ppo import action_value_advantages

    config = load_config("config/local.json").with_overrides({
        "model.critic_kind": "action", "model.d_model": 8, "model.num_heads": 2,
        "model.transformer_ff_dim": 16, "model.policy_hidden": [8],
    })
    environment = make_model_env("masked_cartpole", config.environment_for_task("masked_cartpole"), 0,
                                 config["model"])
    model = model_for_environment(environment, config["model"], torch.device("cpu"))
    transform = _symlog_q(model)
    condition = torch.zeros(2, 8)
    taken = transform.to_target(torch.tensor([0.0, -100.0]))
    advantages = action_value_advantages(
        model, condition, taken, torch.zeros(2, 1), torch.tensor([0]), transform,
        {"q_advantage_mix": 1.0, "normalize_advantage": False},
    )
    # A = Q(a) - E_pi Q = (0 - (-50), -100 - (-50)); averaging symlog(Q) gave E_pi Q = -9.05
    torch.testing.assert_close(advantages[:, 0], torch.tensor([50.0, -50.0]), atol=1e-3, rtol=0)


def test_baseline_action_value_advantage_is_centred_in_raw_units():
    from sb_pomdp.baselines import ObservationActorCritic
    from sb_pomdp.train_baselines import _mix_action_value_advantages

    model = ObservationActorCritic(3, action_kind="discrete", hidden_dims=[8], discrete_actions=2,
                                   critic_kind="action")
    transform = _symlog_q(model.heads)
    taken = transform.to_target(torch.tensor([0.0, -100.0]))
    advantages = _mix_action_value_advantages(
        model.heads, torch.zeros(2, 8), taken, torch.zeros(2),
        {"q_advantage_mix": 1.0, "normalize_advantage": False, "value_target_transform": "symlog"},
    )
    torch.testing.assert_close(advantages, torch.tensor([50.0, -50.0]), atol=1e-3, rtol=0)
    value = model.heads.value(torch.zeros(1, 8), value_transform=transform)
    assert transform.to_raw(value).item() == pytest.approx(-50.0, abs=1e-3)


# --- diagnostics: exact filter fed normalised observations, light actor input without o_t (Neon); the GRU /
# PF "belief itself (raw)" row read the projected features (Astra) -------------------------------------------


def _diagnostic(name):
    import runpy
    import sys
    from pathlib import Path

    path = str(Path(__file__).resolve().parents[2] / "scripts" / name)
    argv, sys.argv = sys.argv, [path]  # the scripts read their run directories from sys.argv
    try:
        namespace = runpy.run_path(path)
    finally:
        sys.argv = argv
    namespace["play"].__globals__["EPISODES"] = 1
    return namespace


@pytest.mark.parametrize("script", ["diag_tps_pfsame.py", "diag_multi.py"])
@pytest.mark.parametrize("inputs", [{"input_normalize_observations": True},
                                    {"input_fourier_frequencies": [1, 2], "input_previous_reward": True}])
def test_diagnostic_exact_filter_gets_physical_observations(script, inputs):
    from sb_pomdp.envs import make_env

    physical_observations = _diagnostic(script)["physical_observations"]
    environment = {"name": "mountain_hike", **TPS_ENVIRONMENT}
    raw, encoded = make_env("mountain_hike", environment, seed=3), make_model_env("mountain_hike", environment, 3, inputs)
    rows_raw, rows_encoded = [raw.reset(seed=3)[0]], [encoded.reset(seed=3)[0]]
    for action in ([0.3, -0.2], [-0.1, 0.4]):
        rows_raw.append(raw.step(action)[0])
        rows_encoded.append(encoded.step(action)[0])
    recovered = physical_observations(np.stack(rows_encoded), "mountain_hike", environment, inputs)
    np.testing.assert_allclose(recovered[:, : raw.observation_dim], np.stack(rows_raw), rtol=1e-5, atol=1e-5)
    plain = np.stack(rows_raw)
    assert physical_observations(plain, "mountain_hike", environment, {}) is not None
    np.testing.assert_array_equal(physical_observations(plain, "mountain_hike", environment, {}), plain)


def _checkpoint(tmp_path, config, model, method=None):
    payload = {"task": "mountain_hike", "config": config.to_dict(), "model": model.state_dict()}
    if method is not None:
        payload["method"] = method
    (tmp_path / "checkpoints").mkdir()
    torch.save(payload, tmp_path / "checkpoints" / "latest.pt")


def test_diagnostic_raw_recurrent_row_is_the_state_before_the_projection(tmp_path):
    from sb_pomdp.train_baselines import _make_model

    config = load_config(LIGHT_V2_TPS).with_overrides({
        **SMALL_SCORE_MODEL, "environment.tasks.mountain_hike.horizon": 3,
        "comparison.gru_encoder_hidden": [4], "comparison.gru_hidden_dim": 5,
        "model.input_normalize_observations": True,
    })
    environment = make_model_env("mountain_hike", config.environment_for_task("mountain_hike"), 0, config["model"])
    model = _make_model(environment, "gru", config["model"], config["comparison"], torch.device("cpu"))
    assert not isinstance(model.condition_projection, torch.nn.Identity)
    _checkpoint(tmp_path, config, model, method="gru")
    record = _diagnostic("diag_tps_pfsame.py")["play"](tmp_path)[2]
    assert len(record) == 3
    assert record[0][2].shape == (5,)  # the GRU state, not the projected policy condition
    assert record[0][0].shape == (model.policy_condition_dim,)  # the actor input (no o_t in this config)


def test_diagnostic_light_agent_row_is_the_actor_input(tmp_path):
    config = load_config(LIGHT_V2_TPS).with_overrides({
        **SMALL_SCORE_MODEL, "environment.tasks.mountain_hike.horizon": 3,
        "model.policy_observation_input": True, "model.continuous_policy_kind": "gaussian",
    })
    environment = make_model_env("mountain_hike", config.environment_for_task("mountain_hike"), 0, config["model"])
    model = model_for_environment(environment, config["model"], torch.device("cpu"))
    _checkpoint(tmp_path, config, model)
    record = _diagnostic("diag_tps_pfsame.py")["play"](tmp_path)[2]
    assert len(record) == 3
    assert record[0][0].shape == (int(config["model"]["d_model"]) + environment.observation_dim,)
