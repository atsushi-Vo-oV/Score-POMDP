# Later-observation prediction ("rxn"): the auxiliary loss that trains the belief

Implementation: `src/sb_pomdp/future_prediction.py`, called from `train.py` (score beliefs) and `train_baselines.py`
(GRU / particle filter). Settings: `model.future_prediction_*`. Off when `future_prediction_steps = 0`.

## Idea

The belief at time $t$ should hold what is needed to predict the observations that follow, given the actions that
will be taken. A small predictor reads the belief and outputs a density of the observation $k$ steps later,
$k = 1, \dots, K_{\max}$. The belief and the predictor are trained together by maximum likelihood on the rollout that
PPO has just collected. With `future_prediction_freeze_belief = true` this loss is the **only** thing that updates the
belief; PPO then trains the read-out, the actor and the critic on top of a frozen belief.

## Notation

- Rollout of $T$ rows and $N$ environments: observations $o_{t,n}$, actions $a_{t,n}$ (the action taken at row $t$),
  episode-start flags.
- Belief at row $t$: $b_{t,n}$. For the score belief it is the particle set $\{x^{(i)}_{t,n}\}_{i=1}^{K}$; for the
  GRU it is the recurrent output $h_{t,n}$; for the particle filter it is the particles with log-weights
  $\{(x^{(i)}_{t,n}, \log w^{(i)}_{t,n})\}$.
- Training pairs: all $(t, n, k)$ with $1 \le k \le K_{\max}$ (`future_prediction_max_lead`) such that rows
  $t+1, \dots, t+k$ contain no episode start, so row $t+k$ lies in the same episode as row $t$.
- Action input: $\alpha_{t,n,k} = (a_{t}, \dots, a_{t+k-1}, 0, \dots, 0) \in \mathbb{R}^{K_{\max} d_a}$ (left-aligned,
  zero after the lead) and the one-hot vector $e_k \in \{0,1\}^{K_{\max}}$ of the lead.
- Target: $y_{t,n,k} = (o_{t+k,n} - \mu) / \sigma$, where $\mu, \sigma$ are the running per-channel mean and standard
  deviation of every observation seen so far (`future_prediction_normalize_observations`; a channel with
  $\sigma < 10^{-6}$ uses $\sigma = 1$). When `model.input_previous_reward` is on, the previous reward is one of the
  observation channels and is therefore predicted as well.

## Predictive density

A multilayer perceptron $g_\phi$ (`future_prediction_hidden`, SiLU) is applied in one of two ways.

**Particles** (score belief, particle filter). Each particle is one hypothesis:

$$
(m^{(i)}, \ell^{(i)}) = g_\phi\big(x^{(i)}_{t}, \alpha, e_k\big), \qquad
s^{(i)} = \max\!\big(\exp(\mathrm{clip}(\ell^{(i)}, -4, 3)),\ \sigma_{\min}\big),
$$

$$
p_\phi(y \mid b_t, \alpha, k) = \sum_{i=1}^{K} \omega^{(i)}\, \mathcal{N}\!\big(y;\ m^{(i)},\ \mathrm{diag}(s^{(i)})^2\big),
\qquad \omega^{(i)} = \tfrac{1}{K} \ \text{(score belief)}, \quad \omega = \mathrm{softmax}(\log w_t) \ \text{(particle filter)}.
$$

**Features** (GRU). The network outputs a mixture of $C$ diagonal Gaussians (`future_prediction_components`):

$$
(\pi_c, m_c, \ell_c)_{c=1}^{C} = g_\phi(h_t, \alpha, e_k), \qquad
p_\phi(y \mid b_t, \alpha, k) = \sum_{c=1}^{C} \mathrm{softmax}(\pi)_c\ \mathcal{N}\!\big(y;\ m_c,\ \mathrm{diag}(s_c)^2\big).
$$

**Set** (`future_prediction_particle_head = "set_mixture"`, for particle beliefs). The particles are embedded one by one,
averaged, and the average is read like a feature vector, so a particle belief gets the same weighted mixture as the GRU:

$$
ar e_t = \sum_{i=1}^{K} \omega^{(i)}\, \psi_\phiig(x^{(i)}_tig), \qquad
(\pi_c, m_c, \ell_c)_{c=1}^{C} = g_\phi(ar e_t, lpha, e_k),
$$

with $\psi_\phi$ a two-layer network and the density as in the feature case.

## Loss

Default (`future_prediction_loss = "nll"`):

$$
\mathcal{L}(\theta, \phi) = -\frac{1}{|B|} \sum_{(t,n,k) \in B} \log p_\phi\big(y_{t,n,k} \mid b_{t,n}(\theta),\ \alpha_{t,n,k},\ k\big).
$$

Option `"mse"`: with the predictive mean $\bar m = \sum_i \omega^{(i)} m^{(i)}$ (or $\sum_c \mathrm{softmax}(\pi)_c\, m_c$),

$$
\mathcal{L}(\theta, \phi) = \frac{1}{|B|} \sum_{(t,n,k) \in B} \tfrac{1}{2} \big\lVert \bar m_{t,n,k} - y_{t,n,k} \big\rVert^2 .
$$

$\theta$ are the belief parameters (score networks and transport schedule, or the recurrent / filter parameters, but
not the actor's read-out), $\phi$ the predictor's. $B$ is all pairs, or a uniform random subset of
`future_prediction_max_pairs` pairs drawn anew at every step.

## How the belief is recomputed (`future_prediction_replay`)

The loss needs $b_{t,n}(\theta)$ under the current parameters.

- `stored` (default): $b_t = f_\theta(\mathrm{sg}(\tilde b_{t-1}), o_t, a_{t-1})$, where $\tilde b_{t-1}$ is the belief
  stored when the rollout was collected and $\mathrm{sg}$ stops the gradient. All rows are recomputed at once, each by
  one belief update. The gradient reaches $\theta$ only through the last update.
- `tbptt_1`: the sequence is replayed in time order with the incoming belief detached at every row.
- `full`: the sequence is replayed in time order and the gradient flows through the whole history.

For the score belief one update $f_\theta$ is the particle transport from fresh noise (the stored noise of the
rollout), differentiated through all transport steps.

## Algorithm (one PPO update)

```
collect a rollout of T rows x N environments with the current policy
if freeze_belief:  set requires_grad = False on the belief parameters
run the PPO update (actor, critic, read-out; the belief too unless frozen)
restore requires_grad on the belief parameters

update the running mean / std (mu, sigma) with the rollout's observations
build the pairs (t, n, k), the action inputs alpha and the targets y
repeat future_prediction_steps times:                      # 96 in the experiments
    recompute the beliefs b_{t,n}(theta) of the rollout     # stored / tbptt_1 / full
    B <- all pairs, or a random subset of max_pairs
    L <- loss on B (nll or mse)
    if L is not finite:  skip this step
    g <- gradient of L w.r.t. (theta, phi), clipped to norm 10
    if |g| is not finite:  skip this step
    Adam step on (theta, phi) with rate future_prediction_learning_rate (eps 1e-5)
```

Skipped steps are counted (`skipped_steps` in the log line `future_prediction update=… nll=…`). The Adam optimiser of
this loss is separate from PPO's.

## Settings used in the hike experiments (36 onward)

| Setting | Value |
|---|---|
| `future_prediction_steps` | 96 |
| `future_prediction_max_lead` | 10 |
| `future_prediction_learning_rate` | 1e-4 (1e-3 in experiments 53 to 56) |
| `future_prediction_hidden` | [64, 64] |
| `future_prediction_components` | 16 |
| `future_prediction_sigma_min` | 0.02 |
| `future_prediction_freeze_belief` | true |
| `future_prediction_replay` | stored |
| `future_prediction_normalize_observations` | true |
| `future_prediction_max_pairs` | 0 (all pairs) |
| next-observation pretraining and interleaved phases | off (`prediction_pretrain_steps = prediction_interval_updates = prediction_phase_updates = 0`) |
