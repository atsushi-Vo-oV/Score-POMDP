"""Opt-in auxiliary learning of the belief: predict the observations that come later in the same episode.

After every PPO update of the trainer, ``future_prediction_steps`` Adam steps fit

    p(o_{t+k} | belief_t, a_t .. a_{t+k-1}),        1 <= k <= future_prediction_max_lead

to the observation that actually came ``k`` steps later (same rollout, same episode).  The state is
never used: the targets are the agent's own later observations.  The belief enters through

* a score-particle belief or a weighted particle filter: one network maps EACH particle (with the
  actions taken in between and the lead) to one Gaussian, and the observation is scored under the
  mixture over the particles, ``-log sum_i w_i N(o_{t+k}; mu_i, sigma_i^2)`` (uniform weights, or the
  filter's log-weights).  Each particle gives one Gaussian, so a multimodal future has to come from
  several particles (the network is nonlinear, so a one-group cloud can still be mapped to several
  means: a multimodal loss does not by itself prove a multimodal cloud);
* a recurrent network (GRU / RNN): the feature vector has no particles, so the same kind of network
  outputs a mixture of ``future_prediction_components`` Gaussians (16 by default, as many as the 16
  particles of the compared beliefs).

Defaults: ``future_prediction_steps = 0`` builds nothing (no parameters, no random numbers, and a
run with it off is bit-identical to the code without the feature).

The belief learns here from this loss; with ``future_prediction_freeze_belief = true`` (default) PPO
leaves the belief untouched and trains only the readout, policy and critic.  The predictor, its
Adam state and the update counter are part of the checkpoint, so a segmented run resumes exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import torch
from torch import nn

from .ppo import replay_belief_sequence

FUTURE_PREDICTION_REPLAYS = ("stored", "tbptt_1", "full")
# Attributes of the recurrent baselines that belong to the readout (trained by PPO), not to the belief.
# "feature_net." is the deterministic particle filter's read-out (particles -> pooled features): the
# auxiliary loss reads the particles directly and never reaches it.
_RECURRENT_READOUT_PREFIXES = (
    "heads.", "condition_projection.", "prediction_predictor.", "mgf_vectors", "feature_net."
)
_LOG_STD_MIN = -4.0
_LOG_STD_MAX = 3.0
_GRADIENT_CLIP = 10.0


@dataclass(frozen=True, slots=True)
class FuturePredictionSettings:
    """The ``model.future_prediction_*`` settings of one run."""

    steps: int
    max_lead: int
    learning_rate: float
    hidden: tuple[int, ...]
    components: int
    sigma_min: float
    replay: str
    freeze_belief: bool
    max_pairs: int
    normalize: bool
    loss: str = "nll"
    particle_head: str = "per_particle"

    @classmethod
    def from_model_config(cls, model_config: dict[str, Any]) -> FuturePredictionSettings | None:
        """The settings, or ``None`` when the feature is off (``future_prediction_steps`` = 0)."""

        steps = int(model_config.get("future_prediction_steps", 0))
        if steps == 0:
            return None
        return cls(
            steps=steps,
            max_lead=int(model_config["future_prediction_max_lead"]),
            learning_rate=float(model_config["future_prediction_learning_rate"]),
            hidden=tuple(int(v) for v in model_config["future_prediction_hidden"]),
            components=int(model_config["future_prediction_components"]),
            sigma_min=float(model_config["future_prediction_sigma_min"]),
            replay=str(model_config["future_prediction_replay"]),
            freeze_belief=bool(model_config["future_prediction_freeze_belief"]),
            max_pairs=int(model_config["future_prediction_max_pairs"]),
            normalize=bool(model_config["future_prediction_normalize_observations"]),
            loss=str(model_config.get("future_prediction_loss", "nll")),
            particle_head=str(model_config.get("future_prediction_particle_head", "per_particle")),
        )


def future_pairs(episode_starts: torch.Tensor, max_lead: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All ``(t, n, k)`` with row ``t + k`` in the same episode as row ``t`` (``[T, N]`` start flags).

    ``episode_starts[t, n]`` is true when row ``t`` of environment ``n`` is the first observation of an
    episode, so row ``t + k`` belongs to the same episode exactly when none of rows ``t + 1 .. t + k``
    is a start.  Returns the index tensors (ordered by lead, then time, then environment).
    """

    starts = episode_starts.bool()
    time_steps, environments = starts.shape
    times, envs, leads = [], [], []
    crossed = torch.zeros((time_steps, environments), dtype=torch.bool, device=starts.device)
    for lead in range(1, min(max_lead, time_steps - 1) + 1):
        crossed = crossed[: time_steps - lead]
        crossed = crossed | starts[lead:]
        valid = ~crossed
        t_index, n_index = valid.nonzero(as_tuple=True)
        times.append(t_index)
        envs.append(n_index)
        leads.append(torch.full_like(t_index, lead))
    if not times:
        empty = torch.zeros(0, dtype=torch.long, device=starts.device)
        return empty, empty.clone(), empty.clone()
    return torch.cat(times), torch.cat(envs), torch.cat(leads)


def actions_between(
    previous_actions: torch.Tensor,
    t_index: torch.Tensor,
    n_index: torch.Tensor,
    lead: torch.Tensor,
    max_lead: int,
) -> torch.Tensor:
    """``[B, max_lead * A]``: the actions ``a_t .. a_{t+k-1}``, left-aligned and zero after ``k``.

    ``previous_actions[t]`` is the action that led INTO row ``t`` (the action of row ``t - 1``), so the
    action taken at row ``t + j`` is stored at row ``t + j + 1``.
    """

    batch, features = int(t_index.numel()), int(previous_actions.shape[-1])
    out = previous_actions.new_zeros((batch, max_lead, features))
    last = previous_actions.shape[0] - 1
    for j in range(max_lead):
        rows = (t_index + j + 1).clamp(max=last)
        use = j < lead
        out[:, j] = torch.where(use[:, None], previous_actions[rows, n_index], out[:, j])
    return out.reshape(batch, max_lead * features)


class FuturePredictor(nn.Module):
    """Gaussian (per particle) or Gaussian mixture (from a feature vector) of the later observation."""

    def __init__(
        self,
        *,
        kind: str,
        input_dim: int,
        action_feature_dim: int,
        observation_dim: int,
        max_lead: int,
        hidden: tuple[int, ...],
        components: int,
        sigma_min: float,
    ) -> None:
        super().__init__()
        if kind not in {"particles", "features", "set"}:
            raise ValueError("kind must be particles, features or set")
        self.kind = kind
        self.observation_dim = observation_dim
        self.max_lead = max_lead
        self.action_feature_dim = action_feature_dim
        self.components = components if kind != "particles" else 1
        self.sigma_min = sigma_min
        side = max_lead * action_feature_dim + max_lead
        out = 2 * observation_dim if kind == "particles" else self.components * (1 + 2 * observation_dim)
        # "set": the particles are embedded one by one and averaged (with the filter weights when there are any);
        # the average is read like a feature vector, so a particle belief gets the same weighted mixture as the GRU.
        self.embed: nn.Module | None = None
        if kind == "set":
            self.embed = nn.Sequential(nn.Linear(input_dim, hidden[0]), nn.SiLU(), nn.Linear(hidden[0], hidden[0]))
            input_dim = hidden[0]
        widths = [input_dim + side, *hidden]
        layers: list[nn.Module] = []
        for fan_in, fan_out in pairwise(widths):
            layers += [nn.Linear(fan_in, fan_out), nn.SiLU()]
        layers.append(nn.Linear(widths[-1], out))
        self.network = nn.Sequential(*layers)

    def _side(self, actions: torch.Tensor, lead: torch.Tensor) -> torch.Tensor:
        return torch.cat((actions, nn.functional.one_hot(lead - 1, self.max_lead).to(actions.dtype)), dim=-1)

    def log_likelihood(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        lead: torch.Tensor,
        target: torch.Tensor,
        *,
        log_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``log p(target | belief, actions)`` per row, ``[B]``.

        ``states`` is ``[B, K, D]`` particles (``kind="particles"``) or ``[B, F]`` features; ``target``
        is ``[B, O]``.  ``log_weights`` ``[B, K]`` (any scale) weight the particles of a filter.
        """

        side = self._side(actions, lead)
        if self.kind == "particles":
            batch, particles = states.shape[0], states.shape[1]
            out = self.network(torch.cat((states, side[:, None, :].expand(batch, particles, -1)), dim=-1))
            mean, log_std = out.chunk(2, dim=-1)
            sigma = log_std.clamp(_LOG_STD_MIN, _LOG_STD_MAX).exp().clamp_min(self.sigma_min)
            z = (target[:, None, :] - mean) / sigma
            component = (-0.5 * z.square() - sigma.log()).sum(-1)
            if log_weights is None:
                return torch.logsumexp(component, dim=1) - torch.log(torch.tensor(float(particles), device=component.device))
            return torch.logsumexp(component + torch.log_softmax(log_weights, dim=1), dim=1)
        states = self._pooled(states, log_weights)
        batch = states.shape[0]
        out = self.network(torch.cat((states, side), dim=-1)).reshape(batch, self.components, 1 + 2 * self.observation_dim)
        logit, mean, log_std = out[..., 0], out[..., 1 : 1 + self.observation_dim], out[..., 1 + self.observation_dim :]
        sigma = log_std.clamp(_LOG_STD_MIN, _LOG_STD_MAX).exp().clamp_min(self.sigma_min)
        z = (target[:, None, :] - mean) / sigma
        component = (-0.5 * z.square() - sigma.log()).sum(-1)
        return torch.logsumexp(torch.log_softmax(logit, dim=1) + component, dim=1)

    def mean_prediction(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        lead: torch.Tensor,
        *,
        log_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The predictive mean ``E[target | belief, actions]`` per row, ``[B, O]``: the (weighted) average of the
        per-particle means, or the mixture-weighted average of the component means.  The widths play no part."""

        side = self._side(actions, lead)
        if self.kind == "particles":
            batch, particles = states.shape[0], states.shape[1]
            out = self.network(torch.cat((states, side[:, None, :].expand(batch, particles, -1)), dim=-1))
            mean = out[..., : self.observation_dim]
            if log_weights is None:
                return mean.mean(dim=1)
            return (torch.softmax(log_weights, dim=1)[..., None] * mean).sum(dim=1)
        states = self._pooled(states, log_weights)
        batch = states.shape[0]
        out = self.network(torch.cat((states, side), dim=-1)).reshape(batch, self.components, 1 + 2 * self.observation_dim)
        logit, mean = out[..., 0], out[..., 1 : 1 + self.observation_dim]
        return (torch.softmax(logit, dim=1)[..., None] * mean).sum(dim=1)

    def _pooled(self, states: torch.Tensor, log_weights: torch.Tensor | None) -> torch.Tensor:
        """``[B, K, D]`` particles -> ``[B, H]`` (kind "set"); feature vectors pass through unchanged."""

        if self.embed is None:
            return states
        embedded = self.embed(states)
        if log_weights is None:
            return embedded.mean(dim=1)
        return (torch.softmax(log_weights, dim=1)[..., None] * embedded).sum(dim=1)


class FuturePrediction:
    """The predictor, its Adam optimizer, and the per-update training loop."""

    def __init__(
        self,
        model: nn.Module,
        settings: FuturePredictionSettings,
        *,
        kind: str,
        input_dim: int,
        action_feature_dim: int,
        observation_dim: int,
        belief_parameters: list[nn.Parameter],
        seed: int,
        device: torch.device,
    ) -> None:
        self.settings = settings
        self.belief_parameters = belief_parameters
        # requires_grad flags saved by freeze_belief(True) and restored by freeze_belief(False)
        self._belief_grad_flags: list[bool] | None = None
        self.predictor = FuturePredictor(
            kind=kind,
            input_dim=input_dim,
            action_feature_dim=action_feature_dim,
            observation_dim=observation_dim,
            max_lead=settings.max_lead,
            hidden=settings.hidden,
            components=settings.components,
            sigma_min=settings.sigma_min,
        ).to(device)
        self.optimizer = torch.optim.Adam(
            [*belief_parameters, *self.predictor.parameters()], lr=settings.learning_rate, eps=1e-5
        )
        self.seed = int(seed)
        self.updates_done = 0
        self.skipped_steps = 0  # optimizer steps left out because the loss or the gradient was not finite
        self.observation_count = 0.0
        self.observation_mean = torch.zeros(observation_dim, dtype=torch.float64, device=device)
        self.observation_m2 = torch.zeros(observation_dim, dtype=torch.float64, device=device)

    def _update_scale(self, observations: torch.Tensor) -> None:
        """Running mean and variance (per channel) of every observation seen so far (Chan's update)."""

        batch = observations.reshape(-1, observations.shape[-1]).double()
        count = float(batch.shape[0])
        mean, m2 = batch.mean(0), (batch - batch.mean(0)).square().sum(0)
        total = self.observation_count + count
        delta = mean - self.observation_mean
        self.observation_mean = self.observation_mean + delta * count / total
        self.observation_m2 = self.observation_m2 + m2 + delta.square() * self.observation_count * count / total
        self.observation_count = total

    def _scaled(self, target: torch.Tensor) -> torch.Tensor:
        if not self.settings.normalize:
            return target
        std = (self.observation_m2 / max(self.observation_count, 1.0)).sqrt()
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        return (target - self.observation_mean.to(target.dtype)) / std.to(target.dtype)

    def freeze_belief(self, frozen: bool) -> None:
        """Keep PPO from updating the belief (its gradients become ``None``) when the settings ask for it.

        Unfreezing restores the flags the parameters had before the freeze, so a parameter that
        ``model.freeze_modules`` froze stays frozen (and out of the auxiliary loss's updates).
        """

        if not self.settings.freeze_belief:
            return
        if frozen:
            if self._belief_grad_flags is None:  # idempotent: a second freeze keeps the first flags
                self._belief_grad_flags = [parameter.requires_grad for parameter in self.belief_parameters]
            for parameter in self.belief_parameters:
                parameter.requires_grad_(False)
        elif self._belief_grad_flags is not None:
            for parameter, flag in zip(self.belief_parameters, self._belief_grad_flags, strict=True):
                parameter.requires_grad_(flag)
            self._belief_grad_flags = None

    def train_on(
        self,
        states: Any,
        *,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        episode_starts: torch.Tensor,
    ) -> float:
        """Fit the settings' number of steps on one rollout; returns the final loss.

        The loss is the negative log-likelihood, or the squared error of the predictive mean (loss="mse").

        ``states`` is a callable returning ``(states, log_weights | None)`` with the belief graph
        attached: ``[T, N, K, D]`` particles (with ``[T, N, K]`` log-weights) or ``[T, N, F]`` features.
        """

        t_index, n_index, lead = future_pairs(episode_starts, self.settings.max_lead)
        if t_index.numel() == 0:
            return float("nan")
        self._update_scale(observations)
        actions = actions_between(previous_actions, t_index, n_index, lead, self.settings.max_lead)
        target = self._scaled(observations[t_index + lead, n_index])
        generator = torch.Generator(device=t_index.device).manual_seed(
            1_000_003 * (self.seed + 1) + self.updates_done
        )
        loss_value = float("nan")
        for _ in range(self.settings.steps):
            state, log_weights = states()
            rows = torch.arange(int(t_index.numel()), device=t_index.device)
            if 0 < self.settings.max_pairs < int(rows.numel()):
                rows = torch.randperm(int(rows.numel()), generator=generator, device=rows.device)[
                    : self.settings.max_pairs
                ]
            selected = state[t_index[rows], n_index[rows]]
            weights = None if log_weights is None else log_weights[t_index[rows], n_index[rows]]
            if self.settings.loss == "mse":
                # squared error of the predictive mean: no width can absorb what the belief does not carry
                prediction = self.predictor.mean_prediction(selected, actions[rows], lead[rows], log_weights=weights)
                loss = 0.5 * (prediction - target[rows]).square().sum(-1).mean()
            else:
                loss = -self.predictor.log_likelihood(
                    selected,
                    actions[rows],
                    lead[rows],
                    target[rows],
                    log_weights=weights,
                ).mean()
            self.optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss.detach()):
                self.skipped_steps += 1                 # a non-finite loss: no step (the belief keeps its weights)
                continue
            loss.backward()
            norm = nn.utils.clip_grad_norm_(
                [p for g in self.optimizer.param_groups for p in g["params"]], _GRADIENT_CLIP
            )
            if not torch.isfinite(norm):
                self.optimizer.zero_grad(set_to_none=True)
                self.skipped_steps += 1                 # inf / NaN gradients would turn every weight into NaN
                continue
            self.optimizer.step()
            loss_value = float(loss.detach())
        self.updates_done += 1
        return loss_value

    def state_dict(self) -> dict[str, Any]:
        return {
            "predictor": self.predictor.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates_done": self.updates_done,
            "skipped_steps": self.skipped_steps,
            "observation_count": self.observation_count,
            "observation_mean": self.observation_mean,
            "observation_m2": self.observation_m2,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.predictor.load_state_dict(state["predictor"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates_done = int(state["updates_done"])
        self.skipped_steps = int(state.get("skipped_steps", 0))
        self.observation_count = float(state["observation_count"])
        self.observation_mean = state["observation_mean"].to(self.observation_mean)
        self.observation_m2 = state["observation_m2"].to(self.observation_m2)


def score_future_prediction(
    model: nn.Module,
    model_config: dict[str, Any],
    *,
    action_feature_dim: int,
    observation_dim: int,
    seed: int,
    device: torch.device,
) -> FuturePrediction | None:
    """The helper for a score-particle belief (``None`` when the feature is off)."""

    settings = FuturePredictionSettings.from_model_config(model_config)
    if settings is None:
        return None
    return FuturePrediction(
        model,
        settings,
        kind="set" if settings.particle_head == "set_mixture" else "particles",
        input_dim=int(model.belief.state_dim),
        action_feature_dim=action_feature_dim,
        observation_dim=observation_dim,
        belief_parameters=list(model.belief.parameters()),
        seed=seed,
        device=device,
    )


def score_future_states(
    model: nn.Module,
    rollout: Any,
    model_config: dict[str, Any],
    settings: FuturePredictionSettings,
):
    """Callable recomputing ``[T, N, K, D]`` particles of one rollout under the current parameters."""

    everyone = torch.arange(rollout.rollout_shape[1], device=rollout.observations.device)
    config = dict(model_config, belief_activation_checkpoint=False)

    def states() -> tuple[torch.Tensor, None]:
        particles, _ = replay_belief_sequence(model, rollout, everyone, config, replay=settings.replay)
        return particles, None

    return states


def recurrent_belief_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Parameters of the recurrence itself (observation encoder + GRU, or the whole filter)."""

    return [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith(_RECURRENT_READOUT_PREFIXES)
    ]


def recurrent_future_prediction(
    model: nn.Module,
    model_config: dict[str, Any],
    *,
    action_feature_dim: int,
    observation_dim: int,
    seed: int,
    device: torch.device,
) -> FuturePrediction | None:
    """The helper for a recurrent baseline (GRU / RNN features, or a particle filter's particles)."""

    settings = FuturePredictionSettings.from_model_config(model_config)
    if settings is None:
        return None
    filter_model = getattr(model, "particle_dim", None) is not None
    return FuturePrediction(
        model,
        settings,
        kind=("set" if settings.particle_head == "set_mixture" else "particles") if filter_model else "features",
        input_dim=int(model.particle_dim if filter_model else model.gru.hidden_size),
        action_feature_dim=action_feature_dim,
        observation_dim=observation_dim,
        belief_parameters=recurrent_belief_parameters(model),
        seed=seed,
        device=device,
    )


def recurrent_future_states(model: nn.Module, rollout: Any, settings: FuturePredictionSettings):
    """Callable recomputing the recurrent belief of one rollout: ``(particles, log_weights)`` or features.

    ``stored``: every row is recomputed for ONE step from the hidden state stored when the rollout was
    collected (a constant, as with the score belief's stored replay), all rows at once; ``full`` /
    ``tbptt_1``: the whole sequence is replayed in time order.
    """

    from .train_baselines import replay_recurrent_sequence

    steps, environments = rollout.rollout_shape
    everyone = torch.arange(environments, device=rollout.inputs.device)
    if settings.replay == "stored":
        if rollout.hidden_states is None:
            raise ValueError("the stored recurrent replay needs the rollout's incoming hidden states")
        layers = rollout.hidden_states.shape[1]
        flat_inputs = rollout.inputs.reshape(1, steps * environments, -1)
        flat_starts = rollout.episode_starts.reshape(1, steps * environments)
        # [T, L, N, H] -> [L, T * N, H]
        flat_hidden = rollout.hidden_states.permute(1, 0, 2, 3).reshape(layers, steps * environments, -1)

    def states() -> tuple[torch.Tensor, torch.Tensor | None]:
        if settings.replay == "stored":
            model.encode_sequence(flat_inputs, flat_hidden, flat_starts, temporal_gradient_mode="tbptt_1")
        else:
            replay_recurrent_sequence(model, rollout, everyone, temporal_gradient_mode=settings.replay)
        if getattr(model, "particle_dim", None) is not None:
            particles, log_weights = model.last_sequence_states
            if settings.replay == "stored":
                return (
                    particles.reshape(steps, environments, *particles.shape[2:]),
                    log_weights.reshape(steps, environments, *log_weights.shape[2:]),
                )
            return particles, log_weights
        outputs = model.last_sequence_outputs
        return (outputs.reshape(steps, environments, -1) if settings.replay == "stored" else outputs), None

    return states
