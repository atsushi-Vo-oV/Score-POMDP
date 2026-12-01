# 62 ゴール到着目標版 mirror2 / tps(mirror2-goal / tps-goal)での全モデル比較(環境 64)

- **目的**: 従来の `mirror2` / `tps` は `goal_end=false, goal_reward=0.0` で時間切れまで負の地形報酬を受けながら滞在する形であり、到達率による「解けた感」が見えにくい。`MountainHikeEnv` 既存のゴール終了機能を用いて **ゴール到着を明確な目標とする版** を用意し、**`light-v2`（SVGD 更新式は一切不変）・`GRU`・`PF v3`（＋メモリレス基準線 `observation_mlp`）** の全モデルで初期化・方策学習を調整して比較する。
- **課題設定と N=200 参照値**（held-out `seed=2000000..`）:
  - **`mirror2-goal`**: `horizon=100, observation_noise_std=3.0, mirror_symmetry=true, start_distribution="mirror_corners", terrain_ridges=[0], signpost_width=2.0, signpost_noise_std=0.2, outside_box_cost=-5.0, goal_radius=1.5, goal_reward=150.0, goal_end=true`（`signpost_width=4.0` のままではメモリレスが 99% 到達してしまうため `2.0` へ絞り記憶必須化）。
    - Oracle: **100.0%** (24.4 歩, `+58.9 ± 4.4`) / 厳密 PF: **98.0%** (33.0 歩, `+31.3 ± 6.1`) / 最良メモリレス: **22.5%** (81.5 歩, `-260.5 ± 14.5`)
  - **`tps-goal`**: `horizon=100, observation_noise_std=3.0, teleport_probability=0.03, observation_symmetry="abs", goal_radius=1.5, goal_reward=200.0, goal_end=true`
    - Oracle: **99.0%** (39.5 歩, `+90.7 ± 4.5`) / 厳密 PF (報酬なし): **88.5%** (55.1 歩, `+0.4 ± 10.9`) / 厳密 PF (+報酬): **87.0%** (54.0 歩, `-8.1 ± 13.7`) / 最良メモリレス: **66.5%** (68.8 歩, `-172.3 ± 17.4`)
- **評価指標・学習側の調整（全モデル更新式不変）**:
  - `train.py` / `train_baselines.py` / `td3.py` の評価ログへ `terminated_rate`（ゴール到達率）を追加。
  - 共通: `continuous_policy_kind="gaussian"`, `gaussian_std_mode="parameter"`, `gaussian_log_std_init=0.0`, `gaussian_squashed_entropy=false`, `entropy_coef=0.01`, `learning_rate=0.001`, `bootstrap_on_truncation=true`, `gamma=0.99`, `value_target_transform="symlog"`, `head/trunk_network_kind="mlp"`, `input_normalize_observations=true`, `policy_observation_input=true`, `future_prediction_freeze_belief=true`, `future_prediction_sigma_min=0.2`（`tps-goal` のみ `input_previous_reward=true`）。
  - `light-v2`: SVGD 更新式は一切変えず、`score_output_init_scale=0.05`, `transition_persistence_init=null`, `future_prediction_learning_rate=0.001`, `future_prediction_particle_head="set_mixture"`, `particle_clip=30.0`, `belief_replay="stored"`, `belief_gradient_mode="tbptt_1"`（PPO 中は信念固定のため `sequence` と数学的に等価かつ高速）。
- **CPU 短尺事前検証**（eval 50 話、`mean_action` / `stochastic`）:
  - `mirror2-goal`: `observation_mlp` (122k) **18% / 20%** (`-328.5`), `GRU` (122k) **42% / 32%** (`-207.5`), `PF v3` (122k) **38% / 34%** (`-239.2`), `light-v2` (30k, 8 env) **22% / 20%** (`-272.2`, `particle_clip=0.0%`, 同 30k 時点で GRU 20%・PF 14% を上回る)。
  - `tps-goal`: `observation_mlp` (122k) **30% / 20%** (`-261.0`), `GRU` (122k) **50% / 50%** (`-189.2`), `PF v3` (122k) **52% / 42%** (`-174.5`), `light-v2` (30k, 8 env) **42% / 38%** (`-259.0`, `particle_clip=0.0%`, 同 30k 時点で GRU 8%・PF 14% を大きく上回る)。
- **腕と本数**: 2 課題 × 4 モデル（`light-v2`, `GRU`, `PF v3`, `observation_mlp`）× 5 seeds (`10..14`) = **40 本**（各 64 環境 × 200 更新 = 1,638,400 steps）。seed 10・11 の 16 本を先頭へ、seed 12–14 の 24 本を後ろへ並べる。

  | 課題 | モデル | campaign | 設定 |
  |---|---|---|---|
  | mirror2-goal | light-v2 | `trysvgdlight2-mirror2goal-tf-svgd-v1` | `config/trysvgdlight2_mirror2goal_tf-svgd.json` |
  | mirror2-goal | GRU | `trysvgd-mirror2goal-gru-v1` | `config/trysvgd_mirror2goal_gru.json` |
  | mirror2-goal | PF v3 | `trysvgd-mirror2goal-pf-v3-v1` | `config/trysvgd_mirror2goal_pf_v3.json` |
  | mirror2-goal | observation_mlp | `trysvgd-mirror2goal-mlp-v1` | `config/trysvgd_mirror2goal_mlp.json` |
  | tps-goal | light-v2 | `trysvgdlight2-tpsgoal-tf-svgd-v1` | `config/trysvgdlight2_tpsgoal_tf-svgd.json` |
  | tps-goal | GRU | `trysvgd-tpsgoal-gru-v1` | `config/trysvgd_tpsgoal_gru.json` |
  | tps-goal | PF v3 | `trysvgd-tpsgoal-pf-v3-v1` | `config/trysvgd_tpsgoal_pf_v3.json` |
  | tps-goal | observation_mlp | `trysvgd-tpsgoal-mlp-v1` | `config/trysvgd_tpsgoal_mlp.json` |

- **設定とジョブ**: 生成 `scripts/hikegoal_generate.py`、`config/*goal*.json`（8 個）、`jobs/hikegoal/*_s{10..14}.sh`（40 本）。
- **状態**: 2026-12-02 準備・凍結木 `v72` 投入中。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
