# 58 集合型の予測器を、方策も学習する設定で(light v2、tps / mirror2)

- **背景**: 信念だけの学習(実験 57、tps)で、予測器を「粒子の集合から重みつき 16 成分の混合を出す」形に変えると、light v2 の補助学習の損失は −0.44 → −1.11 になり、GRU(−0.83)を下回った。ただし信念そのものからの符号の読み出しは、今の入力だけと同じ(0.54 / 0.56 / 0.45、GRU は 0.66 / 0.66 / 0.50)で、記憶はまだできていない。
- **問い**: 予測の損失が GRU 並みになった信念で、方策も学習する設定の成績は上がるか。
- **腕**(実験 56 の腕 = 学習率 1e-3 + 粒子の安全弁 ±30 に、`model.future_prediction_particle_head = "set_mixture"` を足す):

  | 課題 | 腕 | campaign | 対照 |
  |---|---|---|---|
  | tps | rxn + 報酬 + 方策に観測 + 集合型 | `trysvgdlight2-tps-tf-svgd-hkfprobsset-v1` | 実験 42(−228 / −223)、実験 56 `hkfprobsl3c` |
  | tps | 上 + 潜在 16・隠れ幅 32 | `trysvgdlight2-tps-tf-svgd-hkfprobssetd16-v1` | 同上 |
  | mirror2 | rxn + 方策に観測 + 集合型 | `trysvgdlight2-mirror2-tf-svgd-hkfpobsset-v1` | 実験 37 / 38(−165 / −239)、実験 56 `hkfpobsl3c` |

- **本数**: seed 10・11 の 6 本。
- **状態**: 2026-11-28、準備。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
