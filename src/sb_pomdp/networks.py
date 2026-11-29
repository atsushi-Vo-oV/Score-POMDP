"""Neural building blocks used by the score-belief actor--critic."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional


def make_mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    *,
    activation: type[nn.Module] = nn.SiLU,
) -> nn.Sequential:
    """Build a small MLP with orthogonal-friendly, smooth activations."""

    if input_dim <= 0 or output_dim <= 0:
        raise ValueError("MLP input and output dimensions must be positive")
    dims = [input_dim, *hidden_dims, output_dim]
    layers: list[nn.Module] = []
    for index, (in_features, out_features) in enumerate(pairwise(dims)):
        layer = nn.Linear(in_features, out_features)
        gain = 1.0 if index == len(dims) - 2 else 2**0.5
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if index != len(dims) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class BeliefSetEncoder(nn.Module):
    """Encode an unordered set of ``(particle, score)`` pairs.

    No positional embedding is used and the final reduction is a mean, so the
    returned representation is invariant to a permutation of particle tokens.
    """

    def __init__(
        self,
        state_dim: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        feedforward_dim: int,
        dropout: float,
        use_scores: bool = True,
        score_dim: int | None = None,
    ) -> None:
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.state_dim = state_dim
        self.use_scores = bool(use_scores)
        # Per-particle features read next to the position: the score (state_dim) or, for SMI,
        # the score and the component log scale (2 * state_dim).
        self.score_dim = state_dim if score_dim is None else int(score_dim)
        self.token_projection = nn.Sequential(
            nn.Linear(state_dim + (self.score_dim if self.use_scores else 0), d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, particles: torch.Tensor, scores: torch.Tensor | None) -> torch.Tensor:
        if scores is None:
            if self.use_scores:
                raise ValueError("scores are required when use_scores is true")
        elif scores.shape != (*particles.shape[:-1], self.score_dim):
            raise ValueError("scores must have shape [batch, particles, score_dim]")
        if particles.ndim != 3 or particles.shape[-1] != self.state_dim:
            raise ValueError(
                f"expected [batch, particles, {self.state_dim}], got {tuple(particles.shape)}"
            )
        tokens = self.token_projection(
            torch.cat((particles, scores), dim=-1) if self.use_scores else particles
        )
        encoded = self.transformer(tokens)
        return self.output_norm(encoded.mean(dim=1))


class DeepSetsBeliefEncoder(nn.Module):
    """Encode particle-score pairs with a Deep Sets mean-pooling network.

    Each pair is processed independently by an element network, the resulting
    features are averaged, and a pooling network maps the pooled feature to the
    common actor--critic condition dimension.  The mean (rather than a sum)
    keeps the feature scale stable when the particle-count ablation changes.
    """

    def __init__(
        self,
        state_dim: int,
        d_model: int,
        feedforward_dim: int,
        dropout: float,
        use_scores: bool = True,
        score_dim: int | None = None,
    ) -> None:
        super().__init__()
        if state_dim <= 0 or d_model <= 0 or feedforward_dim <= 0:
            raise ValueError("Deep Sets dimensions must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.state_dim = state_dim
        self.use_scores = bool(use_scores)
        # Per-particle features read next to the position: the score (state_dim) or, for SMI,
        # the score and the component log scale (2 * state_dim).
        self.score_dim = state_dim if score_dim is None else int(score_dim)
        self.element_encoder = nn.Sequential(
            nn.Linear(state_dim + (self.score_dim if self.use_scores else 0), feedforward_dim),
            nn.LayerNorm(feedforward_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, d_model),
            nn.SiLU(),
        )
        self.pooled_encoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, feedforward_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, particles: torch.Tensor, scores: torch.Tensor | None) -> torch.Tensor:
        if scores is None:
            if self.use_scores:
                raise ValueError("scores are required when use_scores is true")
        elif scores.shape != (*particles.shape[:-1], self.score_dim):
            raise ValueError("scores must have shape [batch, particles, score_dim]")
        if particles.ndim != 3 or particles.shape[-1] != self.state_dim:
            raise ValueError(
                f"expected [batch, particles, {self.state_dim}], got {tuple(particles.shape)}"
            )
        tokens = self.element_encoder(
            torch.cat((particles, scores), dim=-1) if self.use_scores else particles
        )
        return self.pooled_encoder(tokens.mean(dim=1))


class AlphaPoolBeliefEncoder(nn.Module):
    """Mean-pool per-particle trunk features with a strictly linear tail.

    Each pooled output coordinate is the Monte Carlo estimate of a linear
    functional ``<psi_j, b>`` of the belief, so any downstream *linear* map of
    the output is itself a belief-linear functional (the alpha-vector reading).
    No post-pooling network is applied on purpose: convexity in the belief may
    only be introduced by an explicit max/log-sum-exp head.  ``use_scores``
    optionally appends the score vectors to the trunk input; the default keeps
    particle positions only, which removes the observation-feature shortcut
    channel through the score field.
    """

    def __init__(
        self,
        state_dim: int,
        d_model: int,
        feedforward_dim: int,
        *,
        use_scores: bool = False,
        score_dim: int | None = None,
    ) -> None:
        super().__init__()
        if state_dim <= 0 or d_model <= 0 or feedforward_dim <= 0:
            raise ValueError("alpha-pool dimensions must be positive")
        self.state_dim = state_dim
        self.use_scores = bool(use_scores)
        # Per-particle features read next to the position: the score (state_dim) or, for SMI,
        # the score and the component log scale (2 * state_dim).
        self.score_dim = state_dim if score_dim is None else int(score_dim)
        input_dim = state_dim + (self.score_dim if self.use_scores else 0)
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, feedforward_dim),
            nn.LayerNorm(feedforward_dim),
            nn.SiLU(),
            nn.Linear(feedforward_dim, d_model),
            nn.SiLU(),
        )

    def forward(self, particles: torch.Tensor, scores: torch.Tensor | None) -> torch.Tensor:
        if scores is None:
            if self.use_scores:
                raise ValueError("scores are required when use_scores is true")
        elif scores.shape != (*particles.shape[:-1], self.score_dim):
            raise ValueError("scores must have shape [batch, particles, score_dim]")
        if particles.ndim != 3 or particles.shape[-1] != self.state_dim:
            raise ValueError(
                f"expected [batch, particles, {self.state_dim}], got {tuple(particles.shape)}"
            )
        inputs = torch.cat((particles, scores), dim=-1) if self.use_scores else particles
        return self.trunk(inputs).mean(dim=1)


class KANLinear(nn.Module):
    """Kolmogorov-Arnold layer: a learnable B-spline function on every edge.

    Efficient-KAN formulation (Liu et al. 2024, "KAN: Kolmogorov-Arnold
    Networks"): each edge ``i -> j`` carries ``phi_ij(x) = w_b * silu(x) +
    w_s * sum_m c_ijm B_m(x)`` with ``B_m`` cubic B-spline bases on a fixed
    grid over ``[-grid_range, grid_range]``; the unit output is the sum over
    incoming edges.  Outside the grid only the smooth ``silu`` base term is
    active, so the layer degrades gracefully instead of extrapolating splines.
    The map is piecewise polynomial in its input, hence its input gradient
    (needed for ULA scores) and second derivative (needed for the reparameterised
    ``full`` belief gradient) are both well defined and computed by autograd.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        grid_size: int = 8,
        spline_order: int = 3,
        grid_range: float = 3.0,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("KAN layer dimensions must be positive")
        if grid_size <= 0 or spline_order <= 0:
            raise ValueError("KAN grid_size and spline_order must be positive")
        if not grid_range > 0.0:
            raise ValueError("KAN grid_range must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.grid_size = int(grid_size)
        self.spline_order = int(spline_order)
        spacing = 2.0 * float(grid_range) / self.grid_size
        knots = torch.arange(
            -self.spline_order, self.grid_size + self.spline_order + 1
        ) * spacing - float(grid_range)
        self.register_buffer("grid", knots)
        self.base_weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features, self.grid_size + self.spline_order)
        )
        self.spline_scaler = nn.Parameter(torch.ones(self.out_features, self.in_features))
        nn.init.kaiming_uniform_(self.base_weight, a=5**0.5)
        nn.init.normal_(self.spline_weight, std=0.1 / (self.in_features**0.5))

    @property
    def num_bases(self) -> int:
        return self.grid_size + self.spline_order

    def b_splines(self, inputs: torch.Tensor) -> torch.Tensor:
        """Cox-de Boor bases: ``[batch, in_features, grid_size + spline_order]``."""

        if inputs.ndim != 2 or inputs.shape[-1] != self.in_features:
            raise ValueError(
                f"expected inputs [batch, {self.in_features}], got {tuple(inputs.shape)}"
            )
        grid = self.grid.to(inputs.dtype)
        x = inputs[:, :, None]
        bases = ((x >= grid[:-1]) & (x < grid[1:])).to(inputs.dtype)
        for order in range(1, self.spline_order + 1):
            left = (x - grid[: -(order + 1)]) / (grid[order:-1] - grid[: -(order + 1)])
            right = (grid[order + 1 :] - x) / (grid[order + 1 :] - grid[1:-order])
            bases = left * bases[:, :, :-1] + right * bases[:, :, 1:]
        return bases

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        leading = inputs.shape[:-1]
        flat = inputs.reshape(-1, self.in_features)
        base = functional.linear(functional.silu(flat), self.base_weight)
        bases = self.b_splines(flat).reshape(flat.shape[0], -1)
        scaled = (self.spline_weight * self.spline_scaler[:, :, None]).reshape(
            self.out_features, -1
        )
        spline = functional.linear(bases, scaled)
        return (base + spline).reshape(*leading, self.out_features)


def make_kan(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    *,
    grid_size: int = 8,
    spline_order: int = 3,
    grid_range: float = 3.0,
) -> nn.Sequential:
    """Stack KAN layers; the spline edges are the nonlinearity, so no activations."""

    if input_dim <= 0 or output_dim <= 0:
        raise ValueError("KAN input and output dimensions must be positive")
    dims = [input_dim, *hidden_dims, output_dim]
    return nn.Sequential(
        *(
            KANLinear(
                in_features,
                out_features,
                grid_size=grid_size,
                spline_order=spline_order,
                grid_range=grid_range,
            )
            for in_features, out_features in pairwise(dims)
        )
    )


NETWORK_KINDS = ("mlp", "kan")


def count_mlp_parameters(input_dim: int, hidden_dims: Sequence[int], output_dim: int) -> int:
    dims = [input_dim, *hidden_dims, output_dim]
    return sum(i * o + o for i, o in pairwise(dims))


def count_kan_parameters(
    input_dim: int, hidden_dims: Sequence[int], output_dim: int, num_bases: int
) -> int:
    """Spline coefficients + base weight + spline scaler per edge."""

    dims = [input_dim, *hidden_dims, output_dim]
    return sum(i * o * (num_bases + 2) for i, o in pairwise(dims))


def matched_kan_hidden_dims(
    input_dim: int,
    mlp_hidden_dims: Sequence[int],
    output_dim: int,
    num_bases: int,
) -> list[int]:
    """Uniform KAN widths (same depth) whose parameter count is closest to the MLP's.

    A KAN edge carries ``num_bases + 2`` parameters where an MLP edge carries
    one, so a KAN of the same widths is an order of magnitude larger.  This
    keeps the ablation honest by default: same depth, same budget, only the
    edge function class differs.
    """

    if not mlp_hidden_dims:
        return []
    target = count_mlp_parameters(input_dim, mlp_hidden_dims, output_dim)
    depth = len(mlp_hidden_dims)
    best_width, best_gap = 1, None
    for width in range(1, max(mlp_hidden_dims) + 1):
        gap = abs(count_kan_parameters(input_dim, [width] * depth, output_dim, num_bases) - target)
        if best_gap is None or gap < best_gap:
            best_width, best_gap = width, gap
        elif count_kan_parameters(input_dim, [width] * depth, output_dim, num_bases) > target:
            break
    return [best_width] * depth


def make_network(
    kind: str,
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    *,
    kan_grid_size: int = 8,
    kan_spline_order: int = 3,
    kan_grid_range: float = 3.0,
) -> nn.Sequential:
    """Build an MLP or a KAN of the same layer widths."""

    if kind == "mlp":
        return make_mlp(input_dim, hidden_dims, output_dim)
    if kind == "kan":
        return make_kan(
            input_dim,
            hidden_dims,
            output_dim,
            grid_size=kan_grid_size,
            spline_order=kan_spline_order,
            grid_range=kan_grid_range,
        )
    raise ValueError(f"unsupported network kind: {kind!r} (expected mlp or kan)")


class OrthonormalBasisHead(nn.Module):
    """Linear map over a *fixed* orthonormal function basis of the input.

    Function-space policy gradient with one fixed basis: the input ``z`` is
    projected by a frozen orthonormal matrix ``Q`` (rows orthonormal, drawn
    once from a seeded Gaussian and QR-orthogonalised), squashed to
    ``u = tanh(Qz)`` in ``(-1, 1)``, and expanded in the Fourier basis
    ``{1, sqrt(2) cos(k pi u_j), sqrt(2) sin(k pi u_j)}`` for ``k = 1..order`` -
    orthonormal on the uniform measure of ``[-1, 1]`` per coordinate (cosines
    alone would span only even functions).  Only the final linear
    coefficients are trained, so ordinary gradient ascent on them *is* the
    L2 functional gradient of the represented function; the basis never moves.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        projection_dim: int = 16,
        order: int = 4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("basis head dimensions must be positive")
        if projection_dim <= 0 or order <= 0:
            raise ValueError("basis projection_dim and order must be positive")
        self.input_dim = int(input_dim)
        self.projection_dim = int(min(projection_dim, input_dim))
        self.order = int(order)
        generator = torch.Generator().manual_seed(int(seed))
        gaussian = torch.randn(self.input_dim, self.projection_dim, generator=generator)
        q, _ = torch.linalg.qr(gaussian)  # [input_dim, projection_dim], orthonormal columns
        self.register_buffer("projection", q.T.contiguous())
        self.register_buffer("orders", torch.arange(1, self.order + 1, dtype=torch.float32))
        self.feature_dim = 1 + 2 * self.projection_dim * self.order
        self.linear = nn.Linear(self.feature_dim, int(output_dim))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def features(self, inputs: torch.Tensor) -> torch.Tensor:
        u = torch.tanh(inputs @ self.projection.T)  # [..., projection_dim]
        angles = math.pi * u[..., :, None] * self.orders  # [..., projection_dim, order]
        trig = math.sqrt(2.0) * torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
        flat = trig.reshape(*inputs.shape[:-1], 2 * self.projection_dim * self.order)
        ones = torch.ones(*inputs.shape[:-1], 1, device=inputs.device, dtype=inputs.dtype)
        return torch.cat((ones, flat), dim=-1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(self.features(inputs))


HEAD_NETWORK_KINDS = ("mlp", "kan", "basis")
TRUNK_NETWORK_KINDS = ("mlp", "kan")


class NetworkKinds:
    """Which function class builds heads and trunks (set from ``model`` config).

    ``head`` covers value / categorical / Gaussian-parameter heads;
    ``trunk`` covers feature encoders, the diffusion denoiser and the
    particle-filter baseline's networks.  KAN widths follow the MLP parameter
    budget when ``kan_match_parameters`` is on.
    """

    def __init__(
        self,
        *,
        head: str = "mlp",
        trunk: str = "mlp",
        basis_order: int = 4,
        basis_projection_dim: int = 16,
        kan_grid_size: int = 8,
        kan_spline_order: int = 3,
        kan_grid_range: float = 3.0,
        kan_match_parameters: bool = True,
    ) -> None:
        if head not in HEAD_NETWORK_KINDS:
            raise ValueError("head network kind must be mlp, kan, or basis")
        if trunk not in TRUNK_NETWORK_KINDS:
            raise ValueError("trunk network kind must be mlp or kan")
        self.head = head
        self.trunk = trunk
        self.basis_order = int(basis_order)
        self.basis_projection_dim = int(basis_projection_dim)
        self.kan_grid_size = int(kan_grid_size)
        self.kan_spline_order = int(kan_spline_order)
        self.kan_grid_range = float(kan_grid_range)
        self.kan_match_parameters = bool(kan_match_parameters)

    @classmethod
    def from_config(cls, model_config) -> NetworkKinds:
        return cls(
            head=str(model_config.get("head_network_kind", "mlp")),
            trunk=str(model_config.get("trunk_network_kind", "mlp")),
            basis_order=int(model_config.get("basis_order", 4)),
            basis_projection_dim=int(model_config.get("basis_projection_dim", 16)),
            kan_grid_size=int(model_config.get("kan_grid_size", 8)),
            kan_spline_order=int(model_config.get("kan_spline_order", 3)),
            kan_grid_range=float(model_config.get("kan_grid_range", 3.0)),
            kan_match_parameters=bool(model_config.get("kan_match_parameters", True)),
        )


_ACTIVE_KINDS = NetworkKinds()


class use_network_kinds:
    """Context manager selecting the function classes for constructors run inside it."""

    def __init__(self, kinds: NetworkKinds) -> None:
        self._kinds = kinds
        self._previous: NetworkKinds | None = None

    def __enter__(self) -> NetworkKinds:
        global _ACTIVE_KINDS
        self._previous = _ACTIVE_KINDS
        _ACTIVE_KINDS = self._kinds
        return self._kinds

    def __exit__(self, *exc) -> None:
        global _ACTIVE_KINDS
        assert self._previous is not None
        _ACTIVE_KINDS = self._previous


def active_network_kinds() -> NetworkKinds:
    return _ACTIVE_KINDS


def _kan_with_budget(input_dim, hidden_dims, output_dim, kinds: NetworkKinds) -> nn.Sequential:
    widths = list(hidden_dims)
    if kinds.kan_match_parameters and widths:
        widths = matched_kan_hidden_dims(
            input_dim, hidden_dims, output_dim, kinds.kan_grid_size + kinds.kan_spline_order
        )
    return make_kan(
        input_dim,
        widths,
        output_dim,
        grid_size=kinds.kan_grid_size,
        spline_order=kinds.kan_spline_order,
        grid_range=kinds.kan_grid_range,
    )


def make_head_network(input_dim: int, hidden_dims: Sequence[int], output_dim: int) -> nn.Module:
    """Value / policy head in the active function class."""

    kinds = active_network_kinds()
    if kinds.head == "mlp":
        return make_mlp(input_dim, hidden_dims, output_dim)
    if kinds.head == "kan":
        return _kan_with_budget(input_dim, hidden_dims, output_dim, kinds)
    return OrthonormalBasisHead(
        input_dim,
        output_dim,
        projection_dim=kinds.basis_projection_dim,
        order=kinds.basis_order,
    )


def make_trunk_network(input_dim: int, hidden_dims: Sequence[int], output_dim: int) -> nn.Module:
    """Encoder / denoiser / filter network in the active function class."""

    kinds = active_network_kinds()
    if kinds.trunk == "mlp":
        return make_mlp(input_dim, hidden_dims, output_dim)
    return _kan_with_budget(input_dim, hidden_dims, output_dim, kinds)


def init_final_linear(module: nn.Module, gain: float) -> None:
    """Orthogonal-init the last ``nn.Linear`` of ``module`` if it has one (KAN has none)."""

    for layer in reversed(list(module.modules())):
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)
            return


class ObservationPredictor(nn.Module):
    """Heteroscedastic next-observation density from particles and the action.

    Predictive-sufficiency auxiliary supervision for the belief: maximising
    ``log (1/K) sum_k N(o_{t+1}; mu(s_k, a_t), sigma(s_k, a_t))`` forces the
    particle set to carry exactly the information needed to predict future
    observations - a sufficient statistic in the predictive-state sense -
    using nothing but the agent's own observation/action stream.  The
    predictor reads particle positions only (never score vectors), so the
    observation-feature shortcut through the encoder cannot satisfy this
    loss; the gradient lands on the belief chain.  The head is auxiliary:
    policy and value never consume its output.
    """

    _LOG_STD_MIN = -4.0
    _LOG_STD_MAX = 3.0

    def __init__(
        self,
        state_dim: int,
        action_feature_dim: int,
        observation_dim: int,
        hidden_dims: Sequence[int],
    ) -> None:
        super().__init__()
        if state_dim <= 0 or action_feature_dim < 0 or observation_dim <= 0:
            raise ValueError("observation predictor dimensions must be positive")
        self.state_dim = state_dim
        self.action_feature_dim = action_feature_dim
        self.observation_dim = observation_dim
        self.network = make_mlp(
            state_dim + action_feature_dim,
            hidden_dims,
            2 * observation_dim,
        )

    def log_likelihood(
        self,
        particles: torch.Tensor,
        action_features: torch.Tensor,
        next_observation: torch.Tensor,
        log_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mixture log-likelihood ``log sum_k w_k p(o' | s_k, a)`` per batch row.

        Uniform weights ``1/K`` by default; ``log_weights [batch, K]`` (unnormalised) weight the
        particles of a weighted filter (DPFRL).  The observation is conditionally independent of
        the history given the state, so the predictive density is this belief mixture.
        """

        if particles.ndim != 3 or particles.shape[-1] != self.state_dim:
            raise ValueError(
                f"expected particles [batch, K, {self.state_dim}], got {tuple(particles.shape)}"
            )
        batch, num_particles = particles.shape[0], particles.shape[1]
        if action_features.shape != (batch, self.action_feature_dim):
            raise ValueError("action features must have shape [batch, action_feature_dim]")
        if next_observation.shape != (batch, self.observation_dim):
            raise ValueError("next observation must have shape [batch, observation_dim]")
        expanded_actions = action_features[:, None, :].expand(
            batch, num_particles, self.action_feature_dim
        )
        outputs = self.network(torch.cat((particles, expanded_actions), dim=-1))
        mean, log_std = outputs.chunk(2, dim=-1)
        log_std = log_std.clamp(self._LOG_STD_MIN, self._LOG_STD_MAX)
        target = next_observation[:, None, :]
        per_dim = (
            -0.5 * ((target - mean) / log_std.exp()).square()
            - log_std
            - 0.5 * math.log(2.0 * math.pi)
        )
        per_particle = per_dim.sum(dim=-1)
        if log_weights is not None:
            return torch.logsumexp(per_particle + torch.log_softmax(log_weights, dim=-1), dim=1)
        return torch.logsumexp(per_particle, dim=1) - math.log(num_particles)


class ActionValueHead(nn.Module):
    """Action-value critic ``Q(c, a)`` on top of the policy condition ``c``.

    Discrete actions: one forward pass emits ``Q(c, .)`` for every action.
    Continuous actions: ``Q(c, a)`` from the concatenation ``[c, a]``.  Used by
    the action-value PPO variant, where the on-policy lambda-return of the
    executed action is the regression target (a SARSA/Q(lambda) critic) and the
    advantage is ``Q(c, a) - E_{a' ~ pi}[Q(c, a')]`` (Q-Prop / IPG style).
    """

    def __init__(
        self,
        condition_dim: int,
        hidden_dims: Sequence[int],
        *,
        discrete_actions: int | None = None,
        action_dim: int | None = None,
    ) -> None:
        super().__init__()
        if (discrete_actions is None) == (action_dim is None):
            raise ValueError("give exactly one of discrete_actions or action_dim")
        self.discrete = discrete_actions is not None
        if self.discrete:
            assert discrete_actions is not None
            if discrete_actions < 2:
                raise ValueError("discrete_actions must be at least 2")
            self.num_actions = int(discrete_actions)
            self.network = make_head_network(condition_dim, hidden_dims, self.num_actions)
        else:
            assert action_dim is not None
            if action_dim <= 0:
                raise ValueError("action_dim must be positive")
            self.action_dim = int(action_dim)
            self.network = make_head_network(condition_dim + self.action_dim, hidden_dims, 1)

    def all_values(self, condition: torch.Tensor) -> torch.Tensor:
        if not self.discrete:
            raise ValueError("all_values is only defined for discrete actions")
        return self.network(condition)

    def forward(self, condition: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        if self.discrete:
            values = self.network(condition)
            return values.gather(-1, action.long().reshape(-1, 1)).squeeze(-1)
        if action.shape != (condition.shape[0], self.action_dim):
            raise ValueError(
                f"expected actions [{condition.shape[0]}, {self.action_dim}], got {tuple(action.shape)}"
            )
        return self.network(torch.cat((condition, action), dim=-1)).squeeze(-1)


def expected_action_value(
    head: ActionValueHead,
    condition: torch.Tensor,
    *,
    policy_condition: torch.Tensor | None = None,
    categorical_logits: torch.Tensor | None = None,
    sample_actions=None,
    num_samples: int = 8,
    value_transform=None,
) -> torch.Tensor:
    """``E_{a ~ pi(.|policy)} Q(critic, a)`` without gradient.

    Exact for discrete policies (``categorical_logits``); a Monte Carlo average
    over ``num_samples`` policy samples otherwise (``sample_actions`` maps a
    policy-condition batch to actions).  Omitting ``policy_condition`` preserves
    the shared-condition path.  Sampling uses the policy's own RNG path.

    The head predicts ``value_transform.to_target(Q)`` (e.g. symlog).  With a
    non-identity ``value_transform`` the expectation is taken in raw return
    units and mapped back, ``to_target(E[to_raw(Q)])``, so that ``to_raw`` of the
    result is ``E_pi[Q]`` in the units of the advantages and bootstraps; the mean
    of the transformed values would be biased (Jensen: for symlog,
    ``symexp(E[symlog Q]) != E[Q]``).
    """

    if policy_condition is None:
        policy_condition = condition
    transform = None if value_transform is None or value_transform.is_identity else value_transform
    with torch.no_grad():
        if head.discrete:
            if categorical_logits is None:
                raise ValueError("discrete expected values need the categorical logits")
            probabilities = torch.softmax(categorical_logits, dim=-1)
            values = head.all_values(condition)
            if transform is not None:
                return transform.to_target((probabilities * transform.to_raw(values)).sum(dim=-1))
            return (probabilities * values).sum(dim=-1)
        if sample_actions is None or num_samples <= 0:
            raise ValueError("continuous expected values need an action sampler and samples")
        repeated_policy = policy_condition.repeat_interleave(num_samples, dim=0)
        repeated_critic = condition.repeat_interleave(num_samples, dim=0)
        actions = sample_actions(repeated_policy)
        values = head(repeated_critic, actions).reshape(condition.shape[0], num_samples)
        if transform is not None:
            return transform.to_target(transform.to_raw(values).mean(dim=1))
        return values.mean(dim=1)


class RewardPredictor(nn.Module):
    """Heteroscedastic reward density from particles and the executed action.

    Companion of :class:`ObservationPredictor` for the reward stream: maximising
    ``log (1/K) sum_k N(r_t; mu(s_k, a_t), sigma(s_k, a_t))`` asks the particle
    set to carry whatever the *observed* reward depends on.  Rewards are part of
    the agent's own experience stream, so this is state-free supervision; the
    head is auxiliary and never feeds policy or value.
    """

    _LOG_STD_MIN = -4.0
    _LOG_STD_MAX = 3.0

    def __init__(
        self,
        state_dim: int,
        action_feature_dim: int,
        hidden_dims: Sequence[int],
    ) -> None:
        super().__init__()
        if state_dim <= 0 or action_feature_dim < 0:
            raise ValueError("reward predictor dimensions must be positive")
        self.state_dim = state_dim
        self.action_feature_dim = action_feature_dim
        self.network = make_mlp(state_dim + action_feature_dim, hidden_dims, 2)

    def log_likelihood(
        self,
        particles: torch.Tensor,
        action_features: torch.Tensor,
        reward: torch.Tensor,
    ) -> torch.Tensor:
        """Mixture log-likelihood ``log (1/K) sum_k p(r | s_k, a)`` per batch row."""

        if particles.ndim != 3 or particles.shape[-1] != self.state_dim:
            raise ValueError(
                f"expected particles [batch, K, {self.state_dim}], got {tuple(particles.shape)}"
            )
        batch, num_particles = particles.shape[0], particles.shape[1]
        if action_features.shape != (batch, self.action_feature_dim):
            raise ValueError("action features must have shape [batch, action_feature_dim]")
        if reward.shape != (batch,):
            raise ValueError("reward must have shape [batch]")
        expanded_actions = action_features[:, None, :].expand(
            batch, num_particles, self.action_feature_dim
        )
        outputs = self.network(torch.cat((particles, expanded_actions), dim=-1))
        mean, log_std = outputs[..., 0], outputs[..., 1]
        log_std = log_std.clamp(self._LOG_STD_MIN, self._LOG_STD_MAX)
        target = reward[:, None]
        per_particle = (
            -0.5 * ((target - mean) / log_std.exp()).square()
            - log_std
            - 0.5 * math.log(2.0 * math.pi)
        )
        return torch.logsumexp(per_particle, dim=1) - math.log(num_particles)


class SetMixturePredictor(nn.Module):
    """Mixture-density predictor read from the whole particle set (DeepSets -> MDN).

    Alternative to the per-particle predictors: a permutation-invariant DeepSets
    network ``rho(mean_k phi(x_k, a))`` maps the particle set and the action to
    the parameters of an ``M``-component diagonal-Gaussian mixture over the
    target (next observation or reward).  Unlike the per-particle mixture, the
    component count is decoupled from ``K`` and the components can represent
    structure that no single particle carries (e.g. the set's spread).  Same
    ``log_likelihood`` interface, so the auxiliary losses are unchanged.
    """

    _LOG_STD_MIN = -4.0
    _LOG_STD_MAX = 3.0

    def __init__(
        self,
        state_dim: int,
        action_feature_dim: int,
        target_dim: int,
        hidden_dims: Sequence[int],
        *,
        components: int = 4,
    ) -> None:
        super().__init__()
        if state_dim <= 0 or action_feature_dim < 0 or target_dim <= 0:
            raise ValueError("set mixture predictor dimensions must be positive")
        if components <= 0:
            raise ValueError("components must be positive")
        widths = list(hidden_dims)
        if not widths:
            raise ValueError("hidden_dims must not be empty")
        self.state_dim = state_dim
        self.action_feature_dim = action_feature_dim
        self.target_dim = target_dim
        self.components = int(components)
        feature_dim = widths[-1]
        self.element_network = make_mlp(state_dim + action_feature_dim, widths[:-1], feature_dim)
        self.pooled_network = make_mlp(
            feature_dim + action_feature_dim,
            widths,
            self.components * (1 + 2 * target_dim),
        )
        # Spread the initial component means so the mixture does not start (and
        # stay) collapsed on one Gaussian; a symmetric start is a stationary point.
        last = [m for m in self.pooled_network.modules() if isinstance(m, nn.Linear)][-1]
        with torch.no_grad():
            offsets = (
                torch.linspace(-1.0, 1.0, self.components)
                if self.components > 1
                else torch.zeros(1)
            )
            mean_bias = last.bias[self.components : self.components + self.components * target_dim]
            mean_bias.copy_(offsets[:, None].expand(self.components, target_dim).reshape(-1))

    def mixture_parameters(
        self, particles: torch.Tensor, action_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Log-weights ``[batch, M]``, means and log-stds ``[batch, M, target_dim]``."""

        if particles.ndim != 3 or particles.shape[-1] != self.state_dim:
            raise ValueError(
                f"expected particles [batch, K, {self.state_dim}], got {tuple(particles.shape)}"
            )
        batch, num_particles = particles.shape[0], particles.shape[1]
        if action_features.shape != (batch, self.action_feature_dim):
            raise ValueError("action features must have shape [batch, action_feature_dim]")
        tiled = action_features[:, None, :].expand(batch, num_particles, self.action_feature_dim)
        pooled = functional.silu(self.element_network(torch.cat((particles, tiled), dim=-1))).mean(
            dim=1
        )
        outputs = self.pooled_network(torch.cat((pooled, action_features), dim=-1))
        m, d = self.components, self.target_dim
        log_weights = torch.log_softmax(outputs[:, :m], dim=-1)
        means = outputs[:, m : m + m * d].reshape(batch, m, d)
        log_std = (
            outputs[:, m + m * d :].reshape(batch, m, d).clamp(self._LOG_STD_MIN, self._LOG_STD_MAX)
        )
        return log_weights, means, log_std

    def log_likelihood(
        self,
        particles: torch.Tensor,
        action_features: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """``log sum_m w_m N(target; mu_m, diag sigma_m^2)`` per batch row."""

        if target.ndim == 1 and self.target_dim == 1:
            target = target[:, None]
        if target.shape != (particles.shape[0], self.target_dim):
            raise ValueError(f"target must have shape [batch, {self.target_dim}]")
        log_weights, means, log_std = self.mixture_parameters(particles, action_features)
        per_dim = (
            -0.5 * ((target[:, None, :] - means) / log_std.exp()).square()
            - log_std
            - 0.5 * math.log(2.0 * math.pi)
        )
        return torch.logsumexp(log_weights + per_dim.sum(dim=-1), dim=1)


class ConditionMixturePredictor(nn.Module):
    """Mixture-density predictor of the next observation from a model's policy condition.

    ``MLP(condition, action) -> M``-component diagonal-Gaussian mixture.  Every compared
    model (score transformers, GRU, RNN, DPFRL) exposes a ``d_model`` condition vector, so the
    same head reads all of them and the prediction phases train each belief through its own
    representation.  Same ``log_likelihood`` interface as :class:`SetMixturePredictor`.
    """

    _LOG_STD_MIN = -4.0
    _LOG_STD_MAX = 3.0

    def __init__(
        self,
        condition_dim: int,
        action_feature_dim: int,
        target_dim: int,
        hidden_dims: Sequence[int],
        *,
        components: int = 4,
    ) -> None:
        super().__init__()
        if condition_dim <= 0 or action_feature_dim < 0 or target_dim <= 0 or components <= 0:
            raise ValueError("condition mixture predictor dimensions must be positive")
        self.condition_dim = condition_dim
        self.action_feature_dim = action_feature_dim
        self.target_dim = target_dim
        self.components = int(components)
        self.network = make_mlp(
            condition_dim + action_feature_dim, list(hidden_dims), self.components * (1 + 2 * target_dim)
        )
        last = [m for m in self.network.modules() if isinstance(m, nn.Linear)][-1]
        with torch.no_grad():  # spread the initial component means (a symmetric start is stationary)
            offsets = torch.linspace(-1.0, 1.0, self.components) if self.components > 1 else torch.zeros(1)
            mean_bias = last.bias[self.components : self.components + self.components * target_dim]
            mean_bias.copy_(offsets[:, None].expand(self.components, target_dim).reshape(-1))

    def log_likelihood(
        self,
        condition: torch.Tensor,
        action_features: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """``log sum_m w_m N(target; mu_m, diag sigma_m^2)`` per batch row."""

        batch = condition.shape[0]
        if condition.shape != (batch, self.condition_dim):
            raise ValueError(f"condition must have shape [batch, {self.condition_dim}]")
        if action_features.shape != (batch, self.action_feature_dim) or target.shape != (batch, self.target_dim):
            raise ValueError("action features and target must match the condition batch")
        outputs = self.network(torch.cat((condition, action_features), dim=-1))
        m, d = self.components, self.target_dim
        log_weights = torch.log_softmax(outputs[:, :m], dim=-1)
        means = outputs[:, m : m + m * d].reshape(batch, m, d)
        log_std = outputs[:, m + m * d :].reshape(batch, m, d).clamp(self._LOG_STD_MIN, self._LOG_STD_MAX)
        per_dim = -0.5 * ((target[:, None, :] - means) / log_std.exp()).square() - log_std - 0.5 * math.log(2.0 * math.pi)
        return torch.logsumexp(log_weights + per_dim.sum(dim=-1), dim=1)


class AlphaLSEHead(nn.Module):
    """Tempered log-sum-exp over linear pieces: a learned PWLC belief functional.

    Fed with mean-pooled trunk features ``Psi(b)``, every piece
    ``W[o, m] . Psi(b) + c[o, m]`` is a linear functional of the belief and the
    tempered log-sum-exp over the ``m`` axis is its smooth maximum, so each
    output realises ``max_m <alpha_{o,m}, b>`` in the alpha-vector sense.
    ``temperature -> 0`` recovers the hard maximum; the smooth version keeps a
    gradient on every piece, avoiding the dead-piece failure of hard max.
    """

    def __init__(
        self,
        condition_dim: int,
        outputs: int,
        pieces: int,
        temperature: float,
        *,
        init_gain: float = 1.0,
    ) -> None:
        super().__init__()
        if condition_dim <= 0 or outputs <= 0 or pieces <= 0:
            raise ValueError("alpha head dimensions must be positive")
        if not float(temperature) > 0.0:
            raise ValueError("alpha head temperature must be positive")
        self.outputs = int(outputs)
        self.pieces = int(pieces)
        self.temperature = float(temperature)
        self.linear = nn.Linear(condition_dim, self.outputs * self.pieces)
        nn.init.orthogonal_(self.linear.weight, gain=init_gain)
        nn.init.zeros_(self.linear.bias)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        values = self.linear(condition)
        values = values.view(*values.shape[:-1], self.outputs, self.pieces)
        return self.temperature * torch.logsumexp(values / self.temperature, dim=-1)
