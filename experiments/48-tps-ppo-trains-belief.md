# 48 PPO の間も信念を学習させると(tps、rxn 型は維持)

- **背景**: rxn 型の腕(実験 36 以降)はすべて `model.future_prediction_freeze_belief=true` で、PPO の間は信念(GRU の再帰部・粒子フィルタ・light のスコア網)を凍結し、後の観測の予測だけが信念を更新している。Astra(2026-11-27 夜、4 回目)の最有力の指摘: 「制御に必要だから記憶を残す」という学習信号を自分で遮断している。
- **問い**: rxn 型の補助学習は続けたまま、PPO の勾配も信念へ流すと、tps の成績と記憶は良くなるか。
- **腕**(差は `model.future_prediction_freeze_belief=false` の 1 点):

  | モデル | campaign | 対照 | PPO での信念の学習率 |
  |---|---|---|---|
  | GRU | `trysvgd-tps-gru-hkfprobsuf-v1` | 実験 42 `hkfprobs`(−205 / −199) | 1e-3(GRU / PF の最適化は学習率が 1 つ。分ける実装はまだない) |
  | PF v3 | `trysvgd-tps-pf-v3-hkfprobsuf-v1` | 実験 42 `hkfprobs`(−227 / −215) | 1e-3 |
  | light v2 | `trysvgdlight2-tps-tf-svgd-hkfprsiuf-v1` | 実験 41 `hkfprsi`(−224 / −229) | 2.5e-4(`ppo.belief_learning_rate`) |

- **本数**: seed 10・11 の 6 本。
- **注意**: GRU / PF は信念の学習率も 1e-3 になる(Astra の案は 1e-4 に分ける形)。効果が出たら学習率を分ける選択肢を実装して確かめる。
- **状態**: 2026-11-27、準備(コミット a78af65、木 v54、GPU で 3 腕を 1〜2 更新ずつ動作確認)。同日 20:21 に 6 本を先頭へ投入。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
