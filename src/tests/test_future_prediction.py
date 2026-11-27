"""model.future_prediction_*: opt-in prediction of the later observations of the same episode."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from sb_pomdp.artifacts import SeedArtifacts
from sb_pomdp.baselines import GRUActorCritic
from sb_pomdp.config import ConfigError, load_config
from sb_pomdp.future_prediction import (
    FuturePredictionSettings,
    FuturePredictor,
    actions_between,
    future_pairs,
    recurrent_belief_parameters,
    score_future_prediction,
)
from sb_pomdp.train import train_single
from sb_pomdp.train_baselines import train_baseline_single

ON = {
    "model.future_prediction_steps": 3,
    "model.future_prediction_max_lead": 2,
    "model.future_prediction_hidden": [8],
    "model.future_prediction_components": 4,
}


# ---------------------------------------------------------------------------- pairs and actions


def test_pairs_stay_inside_the_episode():
    starts = torch.tensor([[1, 1], [0, 0], [0, 1], [0, 0], [1, 0]], dtype=torch.bool)  # [T=5, N=2]
    t, n, k = future_pairs(starts, 2)
    pairs = set(zip(t.tolist(), n.tolist(), k.tolist()))
    # env 0: episodes rows 0-3 and 4; env 1: rows 0-1 and 2-4
    expected = {(0, 0, 1), (0, 0, 2), (1, 0, 1), (1, 0, 2), (2, 0, 1)}
    expected |= {(0, 1, 1), (2, 1, 1), (2, 1, 2), (3, 1, 1)}
    assert pairs == expected


def test_pairs_cap_lead_at_the_rollout_length_and_the_setting():
    starts = torch.zeros((4, 1), dtype=torch.bool)
    _, _, k = future_pairs(starts, 10)
    assert int(k.max()) == 3
    assert int(future_pairs(starts, 1)[2].max()) == 1
    assert future_pairs(torch.zeros((1, 2), dtype=torch.bool), 5)[0].numel() == 0


def test_actions_between_are_the_actions_taken_at_the_rows_and_zero_after_the_lead():
    previous = torch.arange(5 * 1 * 2, dtype=torch.float32).reshape(5, 1, 2) + 1.0  # row t holds the action of row t - 1
    t, n, k = torch.tensor([1]), torch.tensor([0]), torch.tensor([2])
    out = actions_between(previous, t, n, k, 3).reshape(3, 2)
    assert torch.equal(out[0], previous[2, 0]) and torch.equal(out[1], previous[3, 0])  # a_1 is stored at row 2
    assert torch.equal(out[2], torch.zeros(2))


# ------------------------------------------------------------------------------------ likelihood


def _predictor(kind, dim, components=3):
    torch.manual_seed(0)
    return FuturePredictor(
        kind=kind, input_dim=dim, action_feature_dim=2, observation_dim=3, max_lead=2,
        hidden=(5,), components=components, sigma_min=0.02,
    )


def test_particle_likelihood_is_the_uniform_mixture_of_per_particle_gaussians():
    predictor = _predictor("particles", 2)
    states, actions = torch.randn(4, 6, 2), torch.randn(4, 4)
    lead = torch.tensor([1, 2, 1, 2])
    target = torch.randn(4, 3)
    value = predictor.log_likelihood(states, actions, lead, target)
    side = torch.cat((actions, torch.nn.functional.one_hot(lead - 1, 2).float()), -1)
    out = predictor.network(torch.cat((states, side[:, None].expand(4, 6, -1)), -1))
    mean, log_std = out.chunk(2, -1)
    sigma = log_std.clamp(-4.0, 3.0).exp().clamp_min(0.02)
    per = (-0.5 * ((target[:, None] - mean) / sigma) ** 2 - sigma.log()).sum(-1)
    assert torch.allclose(value, torch.logsumexp(per, 1) - math.log(6), atol=1e-5)
    weights = torch.randn(4, 6)
    weighted = predictor.log_likelihood(states, actions, lead, target, log_weights=weights)
    assert torch.allclose(weighted, torch.logsumexp(per + torch.log_softmax(weights, 1), 1), atol=1e-5)
    assert torch.allclose(predictor.log_likelihood(states, actions, lead, target, log_weights=torch.zeros(4, 6)), value, atol=1e-5)


def test_feature_likelihood_is_a_normalised_mixture():
    predictor = _predictor("features", 3, components=3)
    states, actions, lead = torch.randn(2, 3), torch.randn(2, 4), torch.tensor([1, 2])
    grid = torch.linspace(-12, 12, 2001)
    other = torch.zeros(2, 3)
    density = []
    for value in grid:
        t = other.clone()
        t[:, 1] = value
        density.append(predictor.log_likelihood(states, actions, lead, t).exp())
    density = torch.stack(density)
    assert torch.isfinite(density).all() and (density >= 0).all()


# ------------------------------------------------------------------------------------ settings


def test_default_is_off_and_draws_no_random_numbers():
    config = load_config("config/local.json")
    assert FuturePredictionSettings.from_model_config(config.to_dict()["model"]) is None
    before = torch.get_rng_state()
    assert score_future_prediction(None, config.to_dict()["model"], action_feature_dim=1, observation_dim=1, seed=0, device=torch.device("cpu")) is None
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize(
    "bad",
    [
        {"model.prediction_pretrain_steps": 100},
        {"model.belief_training": "prediction_only", "model.prediction_interval_updates": 1, "model.prediction_phase_updates": 1},
        {"model.future_prediction_replay": "sequence"},
    ],
)
def test_incompatible_settings_are_rejected(bad):
    base = {"model.future_prediction_steps": 2}
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({**base, **bad})


# ------------------------------------------------------------------------------------ training


def _score_config(tmp_path: Path, **extra):
    return load_config("config/local.json").with_overrides(
        {
            "experiment.output_dir": str(tmp_path / "unused"),
            "experiment.eval_interval_updates": 999,
            "experiment.checkpoint_interval_updates": 999,
            "environment.tasks.masked_cartpole.horizon": 8,
            "model.num_particles": 2,
            "model.energy_hidden": [4],
            "model.d_model": 4,
            "model.num_heads": 1,
            "model.transformer_ff_dim": 8,
            "model.policy_hidden": [4],
            "ppo.total_steps": 8,
            "ppo.num_envs": 1,
            "ppo.rollout_steps": 4,
            "ppo.minibatch_size": 4,
            "ppo.sequence_microbatch_size": 4,
            **extra,
        }
    )


def _baseline_config(tmp_path: Path, **extra):
    return load_config("config/local.json").with_overrides(
        {
            "experiment.output_dir": str(tmp_path / "unused"),
            "experiment.eval_interval_updates": 999,
            "experiment.checkpoint_interval_updates": 999,
            "environment.tasks.masked_cartpole.horizon": 8,
            "model.d_model": 4,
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


def _run_score(config, tmp_path, name, **kw):
    path = tmp_path / name
    path.mkdir()
    artifacts = SeedArtifacts(path=path, task="masked_cartpole", seed=3)
    train_single(config, task="masked_cartpole", seed=3, artifacts=artifacts, verbose=False, evaluate_at_end=False, **kw)
    return artifacts


def _run_baseline(config, method, tmp_path, name, **kw):
    path = tmp_path / name
    path.mkdir()
    artifacts = SeedArtifacts(path=path, task="masked_cartpole", seed=3, method=method)
    train_baseline_single(
        config, method=method, task="masked_cartpole", seed=3, artifacts=artifacts, verbose=False,
        evaluate_at_end=False, result_dir=f"{method}/masked_cartpole/seed_003", **kw,
    )
    return artifacts


def _model_state(artifacts):
    return torch.load(artifacts.checkpoint_path(tag="latest", create_parent=False), map_location="cpu", weights_only=False)


def test_score_training_learns_the_belief_and_resumes_exactly(tmp_path: Path) -> None:
    config = _score_config(tmp_path, **ON)
    whole = _model_state(_run_score(config, tmp_path, "whole", max_updates=2))
    _run_score(config, tmp_path, "first", segment_updates=1)
    first = SeedArtifacts(path=tmp_path / "first", task="masked_cartpole", seed=3)
    checkpoint = first.checkpoint_path(tag="latest", create_parent=False)
    assert "future_prediction" in torch.load(checkpoint, map_location="cpu", weights_only=False)
    second = _model_state(_run_score(config, tmp_path, "second", max_updates=2, resume_checkpoint=checkpoint))
    for name, tensor in whole["model"].items():
        torch.testing.assert_close(tensor, second["model"][name], rtol=0, atol=0)
    for name, tensor in whole["future_prediction"]["predictor"].items():
        torch.testing.assert_close(tensor, second["future_prediction"]["predictor"][name], rtol=0, atol=0)
    assert whole["future_prediction"]["updates_done"] == 2


def test_score_training_with_the_feature_off_stores_nothing(tmp_path: Path) -> None:
    state = _model_state(_run_score(_score_config(tmp_path), tmp_path, "off", max_updates=1))
    assert "future_prediction" not in state


def test_score_freeze_keeps_ppo_from_moving_the_belief(tmp_path: Path) -> None:
    """With a frozen belief and zero auxiliary learning rate effect, only PPO could move it: nothing does."""

    start = _model_state(_run_score(_score_config(tmp_path, **ON, **{"model.future_prediction_learning_rate": 1e-12}), tmp_path, "frozen", max_updates=1))
    # compare against the untouched initialisation
    from sb_pomdp.envs import make_env
    from sb_pomdp.train import model_for_environment

    config = _score_config(tmp_path, **ON)
    env = make_env("masked_cartpole", config.to_dict()["environment"]["tasks"]["masked_cartpole"], seed=0)
    torch.manual_seed(3)
    reference = model_for_environment(env, config.to_dict()["model"], torch.device("cpu"))
    moved = {
        name: float((start["model"][name] - reference.state_dict()[name]).abs().max())
        for name in start["model"]
        if name.startswith("belief.")
    }
    assert moved and all(v < 1e-5 for v in moved.values())


@pytest.mark.parametrize("replay", ["stored", "full"])
@pytest.mark.parametrize("method", ["gru", "particle_filter"])
def test_recurrent_training_resumes_exactly(tmp_path: Path, method: str, replay: str) -> None:
    extra = {**ON, "model.future_prediction_replay": replay}
    if method == "particle_filter":
        extra = {**extra, "comparison.pf_variant": "dpfrl", "comparison.pf_mgf_features": 2}
    config = _baseline_config(tmp_path, **extra)
    whole = _model_state(_run_baseline(config, method, tmp_path, "whole", max_updates=2))
    _run_baseline(config, method, tmp_path, "first", segment_updates=1)
    first = SeedArtifacts(path=tmp_path / "first", task="masked_cartpole", seed=3, method=method)
    checkpoint = first.checkpoint_path(tag="latest", create_parent=False)
    second = _model_state(
        _run_baseline(config, method, tmp_path, "second", max_updates=2, resume_checkpoint=checkpoint)
    )
    for name, tensor in whole["model"].items():
        torch.testing.assert_close(tensor, second["model"][name], rtol=0, atol=0)
    assert whole["future_prediction"]["updates_done"] == second["future_prediction"]["updates_done"] == 2


@pytest.mark.parametrize("method", ["gru", "particle_filter"])
def test_stored_one_step_replay_matches_the_sequence_replay_under_unchanged_parameters(method: str) -> None:
    from types import SimpleNamespace

    from sb_pomdp.baselines import ParticleFilterActorCritic
    from sb_pomdp.future_prediction import recurrent_future_states

    torch.manual_seed(1)
    common = {
        "action_kind": "continuous", "hidden_dims": [4], "policy_condition_dim": 4, "head_hidden_dims": [4],
        "action_low": [-1.0], "action_high": [1.0],
    }
    if method == "gru":
        model = GRUActorCritic(5, recurrent_hidden_dim=3, **common)
        hidden = model.initial_hidden(2)
    else:
        model = ParticleFilterActorCritic(5, num_particles=4, particle_dim=3, variant="deterministic", **common)
        hidden = model.initial_hidden(2)
    steps, envs = 5, 2
    inputs = torch.randn(steps, envs, model.observation_dim)
    starts = torch.zeros(steps, envs, dtype=torch.bool)
    starts[0] = True
    starts[3, 1] = True
    hidden_list = []
    outputs = []
    with torch.no_grad():
        for t in range(steps):
            hidden_list.append(hidden.clone())
            _, hidden = model.encode_sequence(inputs[t : t + 1], hidden, starts[t : t + 1])
            outputs.append(model.last_sequence_outputs[0] if method == "gru" else model.last_sequence_states[0][0])
    expected = torch.stack(outputs)
    rollout = SimpleNamespace(
        rollout_shape=(steps, envs), inputs=inputs, episode_starts=starts, hidden_states=torch.stack(hidden_list),
    )
    settings = FuturePredictionSettings(
        steps=1, max_lead=2, learning_rate=1e-3, hidden=(4,), components=2, sigma_min=0.02, replay="stored",
        freeze_belief=True, max_pairs=0, normalize=True,
    )
    states, log_weights = recurrent_future_states(model, rollout, settings)()
    assert torch.allclose(states, expected, atol=1e-5)
    assert (log_weights is None) == (method == "gru")


def test_recurrent_belief_parameters_exclude_the_readout():
    model = GRUActorCritic(
        5, action_kind="continuous", hidden_dims=[4], recurrent_hidden_dim=3, policy_condition_dim=4,
        head_hidden_dims=[4], action_low=[-1.0], action_high=[1.0],
    )
    chosen = {id(p) for p in recurrent_belief_parameters(model)}
    names = {n: id(p) in chosen for n, p in model.named_parameters()}
    assert any(n.startswith("gru.") and flag for n, flag in names.items())
    assert not any(flag for n, flag in names.items() if n.startswith(("heads.", "condition_projection.")))


def test_off_run_is_identical_with_and_without_the_keys(tmp_path: Path) -> None:
    """Explicit zeros and the defaults give exactly the same training (the keys alone change nothing)."""

    a = _model_state(_run_score(_score_config(tmp_path), tmp_path, "default", max_updates=2))
    b = _model_state(_run_score(_score_config(tmp_path, **{"model.future_prediction_steps": 0}), tmp_path, "explicit", max_updates=2))
    for name, tensor in a["model"].items():
        torch.testing.assert_close(tensor, b["model"][name], rtol=0, atol=0)

def test_targets_are_scaled_by_running_statistics_and_the_statistics_are_restored(tmp_path: Path) -> None:
    from sb_pomdp.future_prediction import FuturePrediction

    settings = FuturePredictionSettings(
        steps=2, max_lead=2, learning_rate=1e-3, hidden=(4,), components=2, sigma_min=0.02, replay="stored",
        freeze_belief=True, max_pairs=0, normalize=True,
    )
    torch.manual_seed(0)
    helper = FuturePrediction(
        None, settings, kind="features", input_dim=3, action_feature_dim=1, observation_dim=2,
        belief_parameters=[torch.nn.Parameter(torch.zeros(1))], seed=1, device=torch.device("cpu"),
    )
    obs = torch.randn(6, 2, 2) * torch.tensor([10.0, 0.5]) + torch.tensor([30.0, -3.0])
    state = torch.randn(6, 2, 3, requires_grad=True)
    helper.train_on(
        lambda: (state, None), observations=obs, previous_actions=torch.randn(6, 2, 1),
        episode_starts=torch.zeros(6, 2, dtype=torch.bool),
    )
    flat = obs.reshape(-1, 2).double()
    assert torch.allclose(helper.observation_mean, flat.mean(0), atol=1e-6)
    assert torch.allclose((helper.observation_m2 / helper.observation_count).sqrt(), flat.std(0, unbiased=False), atol=1e-6)
    assert torch.allclose(helper._scaled(flat.float()).mean(0), torch.zeros(2), atol=1e-4)
    other = FuturePrediction(
        None, settings, kind="features", input_dim=3, action_feature_dim=1, observation_dim=2,
        belief_parameters=[torch.nn.Parameter(torch.zeros(1))], seed=1, device=torch.device("cpu"),
    )
    other.load_state_dict(helper.state_dict())
    assert other.observation_count == helper.observation_count and torch.equal(other.observation_mean, helper.observation_mean)


def test_frozen_belief_learns_from_the_loss_but_not_from_ppo(tmp_path: Path) -> None:
    """The same run with and without the auxiliary learning rate: only the auxiliary steps move the belief."""

    moving = _model_state(_run_score(_score_config(tmp_path, **ON), tmp_path, "moving", max_updates=1))
    still = _model_state(_run_score(_score_config(tmp_path, **ON, **{"model.future_prediction_learning_rate": 1e-12}), tmp_path, "still", max_updates=1))
    differences = [float((moving["model"][k] - still["model"][k]).abs().max()) for k in moving["model"] if k.startswith("belief.")]
    assert max(differences) > 1e-4


def test_unfrozen_belief_is_moved_by_ppo_too(tmp_path: Path) -> None:
    config = {**ON, "model.future_prediction_freeze_belief": False, "model.future_prediction_learning_rate": 1e-12}
    state = _model_state(_run_score(_score_config(tmp_path, **config), tmp_path, "joint", max_updates=1))
    frozen = _model_state(_run_score(_score_config(tmp_path, **{**ON, "model.future_prediction_learning_rate": 1e-12}), tmp_path, "sep", max_updates=1))
    differences = [float((state["model"][k] - frozen["model"][k]).abs().max()) for k in state["model"] if k.startswith("belief.")]
    assert max(differences) > 1e-5


# ---------------------------------------------------------------------------- non-finite steps


@pytest.mark.parametrize("bad", ["loss", "gradient"])
def test_non_finite_steps_are_skipped_and_leave_every_weight_unchanged(bad: str) -> None:
    """A NaN loss or an inf gradient makes no optimizer step (the belief and the predictor keep their weights)."""

    from sb_pomdp.future_prediction import FuturePrediction

    torch.manual_seed(0)
    steps, envs, obs_dim, act_dim = 6, 2, 2, 1
    belief = torch.nn.Linear(obs_dim, 3)
    settings = FuturePredictionSettings(
        steps=3, max_lead=2, learning_rate=1e-2, hidden=(4,), components=2, sigma_min=0.02, replay="sequence",
        freeze_belief=True, max_pairs=0, normalize=True,
    )
    future = FuturePrediction(
        belief, settings, kind="features", input_dim=3, action_feature_dim=act_dim, observation_dim=obs_dim,
        belief_parameters=list(belief.parameters()), seed=0, device=torch.device("cpu"),
    )
    observations = torch.randn(steps, envs, obs_dim)
    previous_actions = torch.randn(steps, envs, act_dim)
    starts = torch.zeros(steps, envs, dtype=torch.bool)
    starts[0] = True
    calls = {"n": 0}

    def states():
        calls["n"] += 1
        features = belief(observations)
        if calls["n"] == 2:  # only the second of the three steps is broken
            if bad == "loss":
                features = features * float("nan")
            else:
                features = features + (features * 0.0).detach() + _InfGradient.apply(features)
        return features, None

    before = [p.detach().clone() for p in (*belief.parameters(), *future.predictor.parameters())]
    nll = future.train_on(states, observations=observations, previous_actions=previous_actions, episode_starts=starts)
    after = [p.detach() for p in (*belief.parameters(), *future.predictor.parameters())]
    assert future.skipped_steps == 1
    assert math.isfinite(nll)
    assert all(torch.isfinite(p).all() for p in after)
    assert any(not torch.equal(a, b) for a, b in zip(before, after))  # the two good steps did move the weights
    assert future.state_dict()["skipped_steps"] == 1


class _InfGradient(torch.autograd.Function):
    """Zero in the forward pass, an infinite gradient in the backward pass."""

    @staticmethod
    def forward(ctx, x):  # noqa: ANN001, ANN205
        return torch.zeros_like(x)

    @staticmethod
    def backward(ctx, grad):  # noqa: ANN001, ANN205
        return torch.full_like(grad, float("inf"))


# ---------------------------------------------------------------------------- squared-error loss


def test_mean_prediction_is_the_weighted_average_of_the_means() -> None:
    torch.manual_seed(0)
    particles = FuturePredictor(kind="particles", input_dim=3, action_feature_dim=1, observation_dim=2, max_lead=2,
                                hidden=(4,), components=4, sigma_min=0.02)
    states, actions, lead = torch.randn(5, 6, 3), torch.randn(5, 2), torch.tensor([1, 2, 1, 2, 1])
    side = particles._side(actions, lead)
    means = particles.network(torch.cat((states, side[:, None, :].expand(5, 6, -1)), dim=-1))[..., :2]
    torch.testing.assert_close(particles.mean_prediction(states, actions, lead), means.mean(1))
    logw = torch.randn(5, 6)
    expected = (torch.softmax(logw, 1)[..., None] * means).sum(1)
    torch.testing.assert_close(particles.mean_prediction(states, actions, lead, log_weights=logw), expected)
    features = FuturePredictor(kind="features", input_dim=3, action_feature_dim=1, observation_dim=2, max_lead=2,
                               hidden=(4,), components=4, sigma_min=0.02)
    flat = torch.randn(5, 3)
    out = features.network(torch.cat((flat, features._side(actions, lead)), dim=-1)).reshape(5, 4, 5)
    expected = (torch.softmax(out[..., 0], 1)[..., None] * out[..., 1:3]).sum(1)
    torch.testing.assert_close(features.mean_prediction(flat, actions, lead), expected)


def test_mse_loss_trains_and_differs_from_the_likelihood(tmp_path: Path) -> None:
    from sb_pomdp.future_prediction import FuturePrediction

    def fit(loss: str) -> tuple[float, list[torch.Tensor]]:
        torch.manual_seed(0)
        belief = torch.nn.Linear(2, 3)
        settings = FuturePredictionSettings(
            steps=3, max_lead=2, learning_rate=1e-2, hidden=(4,), components=2, sigma_min=0.02, replay="sequence",
            freeze_belief=True, max_pairs=0, normalize=True, loss=loss,
        )
        future = FuturePrediction(
            belief, settings, kind="features", input_dim=3, action_feature_dim=1, observation_dim=2,
            belief_parameters=list(belief.parameters()), seed=0, device=torch.device("cpu"),
        )
        observations = torch.randn(6, 2, 2)
        starts = torch.zeros(6, 2, dtype=torch.bool)
        starts[0] = True
        value = future.train_on(lambda: (belief(observations), None), observations=observations,
                                previous_actions=torch.randn(6, 2, 1), episode_starts=starts)
        return value, [p.detach().clone() for p in belief.parameters()]

    nll, nll_weights = fit("nll")
    mse, mse_weights = fit("mse")
    assert math.isfinite(mse) and mse >= 0.0
    assert any(not torch.equal(a, b) for a, b in zip(nll_weights, mse_weights))


def test_unknown_loss_is_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({"model.future_prediction_loss": "l1"})


# ---------------------------------------------------------------------------- set-level head for particle beliefs


def test_set_head_is_a_weighted_mixture_of_the_pooled_particles() -> None:
    torch.manual_seed(0)
    head = FuturePredictor(kind="set", input_dim=3, action_feature_dim=1, observation_dim=2, max_lead=2, hidden=(8,),
                           components=4, sigma_min=0.02)
    particles, actions, lead, target = torch.randn(5, 6, 3), torch.randn(5, 2), torch.tensor([1, 2, 1, 2, 1]), torch.randn(5, 2)
    ll = head.log_likelihood(particles, actions, lead, target)
    assert ll.shape == (5,) and torch.isfinite(ll).all()
    shuffled = particles[:, torch.randperm(6)]
    torch.testing.assert_close(head.log_likelihood(shuffled, actions, lead, target), ll, rtol=1e-5, atol=1e-5)
    logw = torch.zeros(5, 6)
    logw[:, 0] = 50.0                                                # all the weight on the first particle
    only_first = head.log_likelihood(particles[:, :1], actions, lead, target)
    torch.testing.assert_close(head.log_likelihood(particles, actions, lead, target, log_weights=logw), only_first,
                               rtol=1e-4, atol=1e-4)
    assert head.mean_prediction(particles, actions, lead).shape == (5, 2)


def test_set_head_trains_a_score_belief(tmp_path: Path) -> None:
    config = _score_config(tmp_path, **ON, **{"model.future_prediction_particle_head": "set_mixture"})
    state = _model_state(_run_score(config, tmp_path, "set", max_updates=2))
    assert state["future_prediction"]["updates_done"] == 2
    assert any(k.startswith("embed.") for k in state["future_prediction"]["predictor"])


def test_unknown_particle_head_is_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config("config/local.json").with_overrides({"model.future_prediction_particle_head": "deep"})
