"""Generate the later-observation-prediction follow-up arms for the hike tasks (experiment 37): configs and job files.

Base for every arm = experiment 36's settings: Gaussian policy with a learned state-independent width (log std 0 at
start), bootstrap at the time limit, learning rate 1e-3, belief learning rate 2.5e-4, KAN heads and trunks (grid 16),
and the later-observation prediction (rxn type, experiment 32: 96 Adam steps per update on the observations up to
max_lead steps ahead, the belief frozen during PPO, no next-observation pretraining or interleaved phases).

  tps      light v2  fpl30   max_lead 30 (on tps the signs show only 10-30 steps after a teleport, for the exact filter)
           light v2  fpu3    300 PPO updates instead of 100
           GRU       fp      the same prediction for the GRU (16-component mixture from the hidden state)
           PF v3     fp      the same prediction for the particle filter
  mirror2  light v2  fpobs   + the actor and critic also read the current observation
           light v2  obs64   no later-observation prediction (usual next-observation prediction), the actor reads the
                             observation, 64 environments per update (4x the data, same number of updates)

Run from the repository root:
    python scripts/hikefp_generate.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LF = chr(10)
BASE_PPO = {"bootstrap_on_truncation": True, "learning_rate": 0.001, "belief_learning_rate": 0.00025}
BASE_MODEL = {"gaussian_std_mode": "parameter", "gaussian_log_std_init": 0.0, "head_network_kind": "kan",
              "trunk_network_kind": "kan", "kan_grid_size": 16}
FP = {"prediction_pretrain_steps": 0, "prediction_interval_updates": 0, "prediction_phase_updates": 0,
      "future_prediction_steps": 96, "future_prediction_max_lead": 10, "future_prediction_learning_rate": 0.0001,
      "future_prediction_hidden": [64, 64], "future_prediction_sigma_min": 0.02, "future_prediction_freeze_belief": True,
      "future_prediction_components": 16, "future_prediction_normalize_observations": True,
      "future_prediction_replay": "stored"}
# (task, arm, source config, comparison keys, model keys, ppo keys, PPO updates, text)
ARMS = [
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {}, {**FP, "future_prediction_max_lead": 30}, {}, 100, "fpl30",
     "light TF-SVGD v2, later observations up to 30 steps ahead"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {}, FP, {"total_steps": 614400}, 300, "fpu3",
     "light TF-SVGD v2, later observations up to 10 steps ahead, 300 PPO updates"),
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]}, FP, {}, 100, "fp", "GRU, later observations up to 10 steps ahead"),
    ("tps", "pf_v3", "trysvgd_tps_pf_v3", {}, FP, {}, 100, "fp", "particle filter v3, later observations up to 10 steps ahead"),
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {}, {**FP, "policy_observation_input": True}, {}, 200, "fpobs",
     "light TF-SVGD v2, later observations up to 10 steps ahead, the actor reads the observation"),
    # experiment 38: the combinations that worked in experiment 37, for every model
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]}, FP, {"total_steps": 614400}, 300, "fpu3", "GRU, later observations, 300 PPO updates"),
    ("tps", "pf_v3", "trysvgd_tps_pf_v3", {}, FP, {"total_steps": 614400}, 300, "fpu3", "particle filter v3, later observations, 300 PPO updates"),
    ("mirror2", "gru", "trysvgd_mirror2_gru", {"methods": ["gru"]}, {**FP, "policy_observation_input": True}, {}, 200, "fpobs",
     "GRU, later observations, the actor reads the observation"),
    ("mirror2", "pf_v3", "trysvgd_mirror2_pf_v3", {}, {**FP, "policy_observation_input": True}, {}, 200, "fpobs",
     "particle filter v3, later observations, the actor reads the observation"),
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {}, {"policy_observation_input": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 1638400}, 200, "obs64",
     "light TF-SVGD v2, the actor reads the observation, 64 environments"),
    # experiment 39: each model's best setting so far plus the reward of the previous step as an input
    # (model.input_previous_reward, the same for every task and method)
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {}, {**FP, "input_previous_reward": True}, {}, 100, "fpr",
     "light TF-SVGD v2, later observations, the previous reward as an input"),
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]}, {**FP, "input_previous_reward": True}, {}, 100, "fpr",
     "GRU, later observations, the previous reward as an input"),
    ("tps", "pf_v3", "trysvgd_tps_pf_v3", {}, {**FP, "input_previous_reward": True}, {}, 100, "fpr",
     "particle filter v3, later observations, the previous reward as an input"),
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {},
     {**FP, "policy_observation_input": True, "input_previous_reward": True}, {}, 200, "fpobsr",
     "light TF-SVGD v2, later observations, the actor reads the observation, the previous reward as an input"),
    ("mirror2", "gru", "trysvgd_mirror2_gru", {"methods": ["gru"]},
     {**FP, "policy_observation_input": True, "input_previous_reward": True}, {}, 200, "fpobsr",
     "GRU, later observations, the actor reads the observation, the previous reward as an input"),
    ("mirror2", "pf_v3", "trysvgd_mirror2_pf_v3", {},
     {**FP, "policy_observation_input": True, "input_previous_reward": True}, {}, 200, "fpobsr",
     "particle filter v3, later observations, the actor reads the observation, the previous reward as an input"),
    # experiment 40: the later-observation loss back-propagated through the whole replayed history
    # (model.future_prediction_replay=full instead of the stored one-step replay), on top of experiment 39 (tps)
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "future_prediction_replay": "full"}, {}, 100, "fprf",
     "GRU, later observations through the whole history, the previous reward as an input"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "future_prediction_replay": "full"}, {}, 100, "fprf",
     "light TF-SVGD v2, later observations through the whole history, the previous reward as an input"),
    ("tps", "pf_v3", "trysvgd_tps_pf_v3", {},
     {**FP, "input_previous_reward": True, "future_prediction_replay": "full"}, {}, 100, "fprf",
     "particle filter v3, later observations through the whole history, the previous reward as an input"),
    # experiment 41: light v2 with the last layer of every score network started at 0.01 x
    # (model.score_output_init_scale; no bound on the particles or the score)
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {},
     {**FP, "policy_observation_input": True, "score_output_init_scale": 0.01}, {}, 200, "fpobssi",
     "light TF-SVGD v2, later observations, the actor reads the observation, score networks start small"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "score_output_init_scale": 0.01}, {}, 100, "fprsi",
     "light TF-SVGD v2, later observations, the previous reward as an input, score networks start small"),
    # experiment 42: tps, experiment 39's arms plus the current observation (with the previous reward) to the actor
    # and critic (model.policy_observation_input), as on mirror2
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "policy_observation_input": True}, {}, 100, "fprobs",
     "GRU, later observations, the previous reward as an input, the actor reads the observation"),
    ("tps", "pf_v3", "trysvgd_tps_pf_v3", {},
     {**FP, "input_previous_reward": True, "policy_observation_input": True}, {}, 100, "fprobs",
     "particle filter v3, later observations, the previous reward as an input, the actor reads the observation"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "policy_observation_input": True}, {}, 100, "fprobs",
     "light TF-SVGD v2, later observations, the previous reward as an input, the actor reads the observation"),
    # experiment 43: light v2 whose transition network starts as a pull back to the previous cloud
    # (experiment 30's v2-initialized: model.transition_persistence_init 4; "mix": also model.transition_persistence_kernel
    # 4, a pull to the NEAR previous particles), on each task's best light setting
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "transition_persistence_init": 4.0}, {}, 100, "fprti",
     "light TF-SVGD v2, later observations, the previous reward as an input, transition starts as a pull to the previous cloud"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "transition_persistence_init": 4.0, "transition_persistence_kernel": 4.0}, {}, 100,
     "fprtm", "light TF-SVGD v2, later observations, the previous reward as an input, transition starts as a pull to the near previous particles"),
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {},
     {**FP, "policy_observation_input": True, "transition_persistence_init": 4.0}, {}, 200, "fpobsti",
     "light TF-SVGD v2, later observations, the actor reads the observation, transition starts as a pull to the previous cloud"),
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {},
     {**FP, "policy_observation_input": True, "transition_persistence_init": 4.0, "transition_persistence_kernel": 4.0}, {}, 200,
     "fpobstm", "light TF-SVGD v2, later observations, the actor reads the observation, transition starts as a pull to the near previous particles"),
    # experiment 44: the later-observation loss as the squared error of the predictive mean instead of the likelihood
    # (model.future_prediction_loss=mse), on each model's experiment 39 / 38 setting
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "future_prediction_loss": "mse"}, {}, 100, "fprmse",
     "light TF-SVGD v2, later observations by squared error, the previous reward as an input"),
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "future_prediction_loss": "mse"}, {}, 100, "fprmse",
     "GRU, later observations by squared error, the previous reward as an input"),
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {},
     {**FP, "policy_observation_input": True, "future_prediction_loss": "mse"}, {}, 200, "fpobsmse",
     "light TF-SVGD v2, later observations by squared error, the actor reads the observation"),
    # experiment 45: tps, the PPO budget of the best arms (GRU: experiment 42, light: experiment 41)
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "policy_observation_input": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 819200}, 100, "fprobs64",
     "GRU, later observations, the previous reward as an input, the actor reads the observation, 64 environments"),
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "policy_observation_input": True}, {"entropy_coef": 0.0}, 100, "fprobse0",
     "GRU, later observations, the previous reward as an input, the actor reads the observation, no entropy bonus"),
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "policy_observation_input": True}, {"total_steps": 614400}, 300, "fprobsu3",
     "GRU, later observations, the previous reward as an input, the actor reads the observation, 300 PPO updates"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "score_output_init_scale": 0.01}, {"total_steps": 614400}, 300, "fprsiu3",
     "light TF-SVGD v2, later observations, the previous reward as an input, score networks start small, 300 PPO updates"),
    # experiment 46: 64 environments per update (4x data, same number of updates) for the other models
    ("tps", "pf_v3", "trysvgd_tps_pf_v3", {},
     {**FP, "input_previous_reward": True, "policy_observation_input": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 819200}, 100, "fprobs64",
     "particle filter v3, later observations, the previous reward as an input, the actor reads the observation, 64 environments"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "score_output_init_scale": 0.01},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 819200}, 100, "fprsi64",
     "light TF-SVGD v2, later observations, the previous reward as an input, score networks start small, 64 environments"),
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {},
     {**FP, "policy_observation_input": True, "input_previous_reward": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 1638400}, 200, "fpobsr64",
     "light TF-SVGD v2, later observations, the actor reads the observation, the previous reward as an input, 64 environments"),
    # experiment 47: light v2 memory on tps (base: experiment 41 hkfprsi) - start each recursive transport from the
    # previous particles (model.langevin_warm_start with the noise proposal), or a wider score network (8 -> 64)
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "score_output_init_scale": 0.01, "langevin_warm_start": True,
      "langevin_proposal": "noise"}, {}, 100, "fprsiws",
     "light TF-SVGD v2, later observations, the previous reward as an input, score networks start small, warm start"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "score_output_init_scale": 0.01, "energy_hidden": [64]}, {}, 100, "fprsih64",
     "light TF-SVGD v2, later observations, the previous reward as an input, score networks start small, score width 64"),
    # experiment 48: tps, PPO also trains the belief (model.future_prediction_freeze_belief=false); the later-observation
    # prediction stays.  GRU / PF: the belief then learns at the PPO rate 1e-3 (one optimizer group); light: 2.5e-4.
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "policy_observation_input": True, "future_prediction_freeze_belief": False}, {},
     100, "fprobsuf", "GRU, later observations, the previous reward, the actor reads the observation, PPO also trains the belief"),
    ("tps", "pf_v3", "trysvgd_tps_pf_v3", {},
     {**FP, "input_previous_reward": True, "policy_observation_input": True, "future_prediction_freeze_belief": False}, {},
     100, "fprobsuf", "particle filter v3, later observations, the previous reward, the actor reads the observation, PPO also trains the belief"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "score_output_init_scale": 0.01, "future_prediction_freeze_belief": False}, {},
     100, "fprsiuf", "light TF-SVGD v2, later observations, the previous reward, score networks start small, PPO also trains the belief"),
    # experiment 49: tps GRU, still more data per update or more updates at 64 environments
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "policy_observation_input": True},
     {"num_envs": 256, "minibatch_size": 8192, "total_steps": 3276800}, 100, "fprobs256",
     "GRU, later observations, the previous reward as an input, the actor reads the observation, 256 environments"),
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "policy_observation_input": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 2457600}, 300, "fprobs64u3",
     "GRU, later observations, the previous reward as an input, the actor reads the observation, 64 environments, 300 PPO updates"),
    # experiment 50: light v2 as an integrator - the transition network starts as a pull back to the mean of the previous
    # cloud (transition_persistence_init 4) and the observation / initial networks start small (score_output_init_scale
    # 0.01; the persistence initialisation overwrites the transition network afterwards), so the cloud mean obeys
    # m_t = m_{t-1} + f(o_t, m_{t-1}, a) / p from the first update; the latent dimension sets how much it can hold.
    *[("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
       {**FP, "input_previous_reward": True, "policy_observation_input": True, "transition_persistence_init": 4.0,
        "score_output_init_scale": 0.01, **extra}, {}, 100, tag,
       f"light TF-SVGD v2 integrator ({text}), later observations, the previous reward, the actor reads the observation")
      for tag, extra, text in (
          ("fprobsi2", {}, "latent 2"),
          ("fprobsi4", {"belief_latent_dim": 4}, "latent 4"),
          ("fprobsi16", {"belief_latent_dim": 16, "energy_hidden": [32]}, "latent 16, score width 32"),
          ("fprobsi16m", {"belief_latent_dim": 16, "energy_hidden": [32], "future_prediction_loss": "mse"},
           "latent 16, score width 32, squared error"))],
    *[("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {},
       {**FP, "policy_observation_input": True, "future_prediction_loss": "mse", "transition_persistence_init": 4.0,
        "score_output_init_scale": 0.01, **extra}, {}, 200, tag,
       f"light TF-SVGD v2 integrator ({text}), later observations by squared error, the actor reads the observation")
      for tag, extra, text in (
          ("fpobsmi2", {}, "latent 2"),
          ("fpobsmi4", {"belief_latent_dim": 4}, "latent 4"),
          ("fpobsmi16", {"belief_latent_dim": 16, "energy_hidden": [32]}, "latent 16, score width 32"))],
    # experiment 51: WITHOUT the reward input, 64 environments (do the bad local optima of mirror2 go away, and how far
    # does tps get on the information the reward-free reference policy has?)
    ("mirror2", "gru", "trysvgd_mirror2_gru", {"methods": ["gru"]}, {**FP, "policy_observation_input": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 1638400}, 200, "fpobs64",
     "GRU, later observations, the actor reads the observation, 64 environments"),
    ("mirror2", "pf_v3", "trysvgd_mirror2_pf_v3", {}, {**FP, "policy_observation_input": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 1638400}, 200, "fpobs64",
     "particle filter v3, later observations, the actor reads the observation, 64 environments"),
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]}, {**FP, "policy_observation_input": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 819200}, 100, "fpobs64",
     "GRU, later observations, the actor reads the observation, 64 environments (no reward input)"),
    # experiment 60: fill the reward-input table at 64 environments (each model with and without the previous reward)
    ("mirror2", "gru", "trysvgd_mirror2_gru", {"methods": ["gru"]},
     {**FP, "policy_observation_input": True, "input_previous_reward": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 1638400}, 200, "fpobsr64",
     "GRU, later observations, the actor reads the observation, the previous reward as an input, 64 environments"),
    ("mirror2", "pf_v3", "trysvgd_mirror2_pf_v3", {},
     {**FP, "policy_observation_input": True, "input_previous_reward": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 1638400}, 200, "fpobsr64",
     "particle filter v3, later observations, the actor reads the observation, the previous reward as an input, 64 environments"),
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {}, {**FP, "policy_observation_input": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 1638400}, 200, "fpobs64",
     "light TF-SVGD v2, later observations, the actor reads the observation, 64 environments (no reward input)"),
    ("tps", "pf_v3", "trysvgd_tps_pf_v3", {}, {**FP, "policy_observation_input": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 819200}, 100, "fpobs64",
     "particle filter v3, later observations, the actor reads the observation, 64 environments (no reward input)"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {}, {**FP, "score_output_init_scale": 0.01},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 819200}, 100, "fpsi64",
     "light TF-SVGD v2, later observations, score networks start small, 64 environments (no reward input)"),
    # experiment 52: tps GRU (experiment 42's arm, 16 environments) with a shorter advantage horizon
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "policy_observation_input": True}, {"gae_lambda": 0.8}, 100, "fprobsl8",
     "GRU, later observations, the previous reward as an input, the actor reads the observation, GAE lambda 0.8"),
    # experiment 49, second round: still more updates / data for the tps GRU
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "policy_observation_input": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 8192000}, 1000, "fprobs64u10",
     "GRU, later observations, the previous reward as an input, the actor reads the observation, 64 environments, 1000 PPO updates"),
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]},
     {**FP, "input_previous_reward": True, "policy_observation_input": True},
     {"num_envs": 256, "minibatch_size": 8192, "total_steps": 9830400}, 300, "fprobs256u3",
     "GRU, later observations, the previous reward as an input, the actor reads the observation, 256 environments, 300 PPO updates"),
    # experiment 49, third round: the same budget for the particle filter
    ("tps", "pf_v3", "trysvgd_tps_pf_v3", {},
     {**FP, "input_previous_reward": True, "policy_observation_input": True},
     {"num_envs": 64, "minibatch_size": 2048, "total_steps": 2457600}, 300, "fprobs64u3",
     "particle filter v3, later observations, the previous reward as an input, the actor reads the observation, 64 environments, 300 PPO updates"),
    # experiment 53: belief-only learning on tps - the PPO learning rate is ~0 (1e-8), so the policy stays the random
    # initial one and only the later-observation prediction trains the belief, for 300 updates (3x the usual budget)
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {}, {**FP, "input_previous_reward": True},
     {"learning_rate": 1e-8, "total_steps": 614400}, 300, "fprbo",
     "light TF-SVGD v2, belief only (PPO rate 1e-8), later observations, the previous reward as an input"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "future_prediction_learning_rate": 0.001},
     {"learning_rate": 1e-8, "total_steps": 614400}, 300, "fprbo3",
     "light TF-SVGD v2, belief only (PPO rate 1e-8), later observations at rate 1e-3, the previous reward as an input"),
    ("tps", "gru", "trysvgd_tps_base", {"methods": ["gru"]}, {**FP, "input_previous_reward": True},
     {"learning_rate": 1e-8, "total_steps": 614400}, 300, "fprbo",
     "GRU, belief only (PPO rate 1e-8), later observations, the previous reward as an input"),
    # experiment 54: light v2 whose memory does not leak at the start.  Measured at initialisation (scratchpad carry.py,
    # 2026-11-28): the location of the previous cloud survives one update by a factor 0.11 with the usual
    # initialisation, 0.00 with every score network at 0.01 x, 0.84 with transition_persistence_init 4 (experiments 43 /
    # 50), 0.999 with 16 (32 is unstable).  Arms: persistence 16, the observation / initial networks at scale s.
    *[("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
       {**FP, "input_previous_reward": True, "policy_observation_input": True, "transition_persistence_init": 16.0,
        "score_output_init_scale": scale, **extra}, {}, 100, tag,
       f"light TF-SVGD v2, persistence 16, observation scale {scale}, {text}, later observations, reward, observation to the actor")
      for tag, scale, extra, text in (
          ("fprobsp16a", 0.1, {}, "latent 2"),
          ("fprobsp16b", 0.01, {}, "latent 2"),
          ("fprobsp16c", 0.3, {}, "latent 2"),
          ("fprobsp16d", 0.1, {"belief_latent_dim": 4}, "latent 4"),
          ("fprobsp16e", 0.1, {"belief_latent_dim": 16, "energy_hidden": [32]}, "latent 16, score width 32"),
          ("fprobsp16f", 0.1, {"future_prediction_learning_rate": 0.001}, "latent 2, prediction rate 1e-3"))],
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "policy_observation_input": True, "future_prediction_learning_rate": 0.001}, {},
     100, "fprobslr3", "light TF-SVGD v2, later observations at rate 1e-3, reward, observation to the actor"),
    *[("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {},
       {**FP, "policy_observation_input": True, "future_prediction_loss": "mse", "transition_persistence_init": 16.0,
        "score_output_init_scale": 0.1, **extra}, {}, 200, tag,
       f"light TF-SVGD v2, persistence 16, observation scale 0.1, {text}, later observations by squared error, observation to the actor")
      for tag, extra, text in (("fpobsmp16a", {}, "latent 2"), ("fpobsmp16d", {"belief_latent_dim": 4}, "latent 4"))],
    # experiment 55: belief-only sweep on tps (PPO rate 1e-8 as experiment 53, 100 updates) around the prediction rate
    # 1e-3, which took the light belief from +0.1..0.5 to -0.47 (GRU -0.9) in experiment 53.
    *[("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
       {**FP, "input_previous_reward": True, "future_prediction_learning_rate": 0.001, **extra},
       {"learning_rate": 1e-8}, 100, tag, f"light TF-SVGD v2, belief only (PPO rate 1e-8), prediction rate 1e-3, {text}")
      for tag, extra, text in (
          ("fprbxclip", {"particle_clip": 30.0}, "particles clipped at +-30 (a safety rail)"),
          ("fprbxp8", {"particle_clip": 30.0, "transition_persistence_init": 8.0, "score_output_init_scale": 0.1},
           "persistence 8, observation scale 0.1"),
          ("fprbxp8s1", {"particle_clip": 30.0, "transition_persistence_init": 8.0}, "persistence 8, usual observation scale"),
          ("fprbxp16", {"particle_clip": 30.0, "transition_persistence_init": 16.0, "score_output_init_scale": 0.1},
           "persistence 16, observation scale 0.1"),
          ("fprbxfull", {"particle_clip": 30.0, "future_prediction_replay": "full"}, "whole-history replay"),
          ("fprbxd4", {"particle_clip": 30.0, "belief_latent_dim": 4}, "latent 4"),
          ("fprbxd16", {"particle_clip": 30.0, "belief_latent_dim": 16, "energy_hidden": [32]}, "latent 16, score width 32"),
          ("fprbxh64", {"particle_clip": 30.0, "energy_hidden": [64]}, "score width 64"),
          ("fprbxmse", {"particle_clip": 30.0, "future_prediction_loss": "mse"}, "squared error"),
          ("fprbxlr3", {"particle_clip": 30.0, "future_prediction_learning_rate": 0.003}, "prediction rate 3e-3"),
          ("fprbxs4", {"particle_clip": 30.0, "future_prediction_steps": 384}, "384 prediction steps per update"),
          ("fprbxp8d16", {"particle_clip": 30.0, "transition_persistence_init": 8.0, "score_output_init_scale": 0.1,
                          "belief_latent_dim": 16, "energy_hidden": [32]}, "persistence 8, latent 16, score width 32"),
          # second round: a longer transport (fixed step size 0.8 / 1.2 instead of the learnable 0.2, whose effective
          # value under SVGD's 1 / K is ~0.02-0.06) lets a WEAK persistence keep the cloud (carry 1.00 at step 0.8 x
          # persistence 4, or 1.2 x 2), so one write moves the cloud by f / p with p = 4 or 2 instead of 16
          *[(f"fprbx{name}", {"particle_clip": 30.0, "langevin_step_size": step, "langevin_step_size_learnable": False,
                              "transition_persistence_init": pers, "score_output_init_scale": scale, **more},
             f"fixed step size {step}, persistence {pers}, observation scale {scale}{text}")
            for name, step, pers, scale, more, text in (
                ("a8p4", 0.8, 4.0, 0.1, {}, ""),
                ("a12p2", 1.2, 2.0, 0.1, {}, ""),
                ("a8p4s3", 0.8, 4.0, 0.3, {}, ""),
                ("a8p4d4", 0.8, 4.0, 0.1, {"belief_latent_dim": 4}, ", latent 4"),
                ("a8p4d16", 0.8, 4.0, 0.1, {"belief_latent_dim": 16, "energy_hidden": [32]}, ", latent 16, score width 32"),
                ("a8p4full", 0.8, 4.0, 0.1, {"future_prediction_replay": "full"}, ", whole-history replay"))],
          # experiment 57 (belief only): standardised belief inputs and the set-level mixture head (Neon, 2026-11-28)
          ("fprbynorm", {"particle_clip": 30.0, "input_normalize_observations": True}, "standardised observations"),
          ("fprbyset", {"particle_clip": 30.0, "future_prediction_particle_head": "set_mixture"}, "set-level mixture head"),
          ("fprbyns", {"particle_clip": 30.0, "input_normalize_observations": True,
                       "future_prediction_particle_head": "set_mixture"}, "standardised observations, set-level mixture head"),
          ("fprbya8p4ns", {"particle_clip": 30.0, "input_normalize_observations": True,
                           "future_prediction_particle_head": "set_mixture", "langevin_step_size": 0.8,
                           "langevin_step_size_learnable": False, "transition_persistence_init": 4.0,
                           "score_output_init_scale": 0.1},
           "standardised observations, set-level mixture head, fixed step size 0.8, persistence 4, observation scale 0.1"),
          ("fprbya8p4nsd4", {"particle_clip": 30.0, "input_normalize_observations": True,
                             "future_prediction_particle_head": "set_mixture", "langevin_step_size": 0.8,
                             "langevin_step_size_learnable": False, "transition_persistence_init": 4.0,
                             "score_output_init_scale": 0.1, "belief_latent_dim": 4, "energy_hidden": [32]},
           "the same with latent 4 and score width 32 (free hidden units)"))],
    # experiment 59 (belief only, the SVGD update rule unchanged): the later-observation loss back-propagated through
    # the whole replayed history - for longer (300 updates) and with the set-level mixture head
    *[("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
       {**FP, "input_previous_reward": True, "future_prediction_learning_rate": 0.001, "particle_clip": 30.0,
        "future_prediction_replay": "full", **extra},
       {"learning_rate": 1e-8, "total_steps": 2048 * updates}, updates, tag,
       f"light TF-SVGD v2, belief only (PPO rate 1e-8), prediction rate 1e-3, whole-history replay{text}")
      for tag, extra, updates, text in (
          # fprbzfull3 was generated without total_steps, so it ran 100 updates (= fprbxfull); fprbzfull3b is the fix
          ("fprbzfull3", {}, 100, ", 300 updates (ran 100: total_steps missing)"),
          ("fprbzfull3b", {}, 300, ", 300 updates"),
          ("fprbzfullset", {"future_prediction_particle_head": "set_mixture"}, 100, ", set-level mixture head"),
          # the persistence initialisation keeps the previous cloud at the start (carry 0.84 / 0.999 at p = 4 / 16
          # instead of 0.11, measured at initialisation), so the replayed gradient is not shrunk step by step; usual observation scale
          ("fprbzfullp8", {"transition_persistence_init": 8.0}, 100, ", persistence 8"),
          ("fprbzfullp16", {"transition_persistence_init": 16.0}, 100, ", persistence 16"))],
    # experiment 56: with PPO - the prediction rate 1e-3 and the particle safety rail (+-30) on each task's light arm
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "policy_observation_input": True, "future_prediction_learning_rate": 0.001,
      "particle_clip": 30.0}, {}, 100, "fprobsl3c",
     "light TF-SVGD v2, later observations at rate 1e-3, particles clipped at +-30, reward, observation to the actor"),
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {},
     {**FP, "policy_observation_input": True, "future_prediction_learning_rate": 0.001, "particle_clip": 30.0}, {}, 200,
     "fpobsl3c", "light TF-SVGD v2, later observations at rate 1e-3, particles clipped at +-30, observation to the actor"),
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {},
     {**FP, "policy_observation_input": True, "future_prediction_loss": "mse", "future_prediction_learning_rate": 0.001,
      "particle_clip": 30.0}, {}, 200, "fpobsml3c",
     "light TF-SVGD v2, later observations by squared error at rate 1e-3, particles clipped at +-30, observation to the actor"),
    # experiment 58: with PPO - experiment 56's arms plus the set-level mixture head (and, second arm, latent 16)
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "policy_observation_input": True, "future_prediction_learning_rate": 0.001,
      "particle_clip": 30.0, "future_prediction_particle_head": "set_mixture"}, {}, 100, "fprobsset",
     "light TF-SVGD v2, set-level mixture head at rate 1e-3, particles clipped at +-30, reward, observation to the actor"),
    ("tps", "light2", "trysvgdlight2_tps_tf-svgd", {},
     {**FP, "input_previous_reward": True, "policy_observation_input": True, "future_prediction_learning_rate": 0.001,
      "particle_clip": 30.0, "future_prediction_particle_head": "set_mixture", "belief_latent_dim": 16,
      "energy_hidden": [32]}, {}, 100, "fprobssetd16",
     "light TF-SVGD v2, set-level mixture head at rate 1e-3, latent 16, score width 32, particles clipped, reward, observation to the actor"),
    ("mirror2", "light2", "trysvgdlight2_mirror2_tf-svgd", {},
     {**FP, "policy_observation_input": True, "future_prediction_learning_rate": 0.001, "particle_clip": 30.0,
      "future_prediction_particle_head": "set_mixture"}, {}, 200, "fpobsset",
     "light TF-SVGD v2, set-level mixture head at rate 1e-3, particles clipped at +-30, observation to the actor"),
]
NAMES = {"light2": ("trysvgdlight2_{t}_tf-svgd-hk{v}", "trysvgdlight2-{t}-tf-svgd-hk{v}-v1", "trysvgdlight2_{t}_svgd-hk{v}"),
         "gru": ("trysvgd_{t}_gru-hk{v}", "trysvgd-{t}-gru-hk{v}-v1", "trysvgd_{t}_gru-hk{v}"),
         "pf_v3": ("trysvgd_{t}_pf_v3-hk{v}", "trysvgd-{t}-pf-v3-hk{v}-v1", "trysvgd_{t}_pf_v3-hk{v}")}
JOB = """#!/bin/bash
#PJM -L rscgrp=b-batch-mig
#PJM -L gpu=1
#PJM -L elapse=168:00:00
#PJM -j
#PJM -S

# later-observation prediction follow-up / {task} / {text} / seed {seed} (experiment 37).
# Experiment 36's settings (Gaussian policy with a learned state-independent width, bootstrap at the time limit,
# learning rate 1e-3, belief rate 2.5e-4, KAN heads and trunks with grid 16) plus the arm's change.
# {updates} PPO updates.
# Segmented: resubmit this same file (or run_shard.sh on the math server) to resume from latest.pt.
set -euo pipefail
export SB_POMDP_CONFIG="config/{config}.json"
export SB_POMDP_SHARD_INDEX={shard}
export SB_POMDP_CAMPAIGN_ID="{campaign}"
export SB_POMDP_SEGMENT_UPDATES={updates}
exec bash jobs/genkai_production.sh
"""


def main() -> None:
    (ROOT / "jobs" / "hikefp").mkdir(parents=True, exist_ok=True)
    for task, arm, source, comparison, model_keys, ppo_keys, updates, variant, text in ARMS:
        name, campaign, stem = (x.format(t=task, v=variant) for x in NAMES[arm])
        cfg = json.loads((ROOT / "config" / f"{source}.json").read_text(encoding="utf-8"))
        cfg["experiment"]["label"] = campaign[:-3]
        cfg["comparison"].update({"continuous_policy_kind": "gaussian", **comparison})
        cfg["ppo"].update({**BASE_PPO, **ppo_keys})
        cfg["model"].update({**BASE_MODEL, **model_keys})
        (ROOT / "config" / f"{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + LF, encoding="utf-8", newline=LF)
        for seed in range(10, 15):
            (ROOT / "jobs" / "hikefp" / f"{stem}_s{seed}.sh").write_text(
                JOB.format(config=name, shard=seed - 9, campaign=campaign, updates=updates, seed=seed, task=task, text=text),
                encoding="utf-8", newline=LF)
    print(f"{len(ARMS)} configs, {5 * len(ARMS)} jobs")


if __name__ == "__main__":
    main()
