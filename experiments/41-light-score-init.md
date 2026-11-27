# 41 light v2 のスコア網を小さく初期化すると(mirror2 / tps)

- **問い**: light v2(全時刻一様開始・アンカーなし・非有界)は、学習前の初期化の時点で、未学習のスコアが環境の時刻ごとに前の粒子を通して繰り返し効くため、粒子が発散することがある(実験 38 の mirror2 seed 13: 更新 1 で 6e17、補助学習の損失があふれて学習できない)。スコア網の最終層を小さく始めれば、粒子やスコアに上限を設けずに発散を防げるか。防げたうえで成績はどうか。Astra(2026-11-27 午後)の提案。
- **選択肢(本体、opt-in)**: `model.score_output_init_scale`(既定 1.0 = これまでと同じ)。初期・観測・遷移のスコア網の最後の線形層の重みとバイアスを、作った直後にこの倍率にする。乱数は使わないので、他の重みの初期値は同じ。`energy_network_kind=mlp` のときだけ。
- **確認(CPU、`scripts/light_init_divergence.py`)**: 未学習のモデルで確率的な行動の 16 話(100 ステップ)を動かしたときの粒子の最大の大きさ。seed 13 は倍率 1 で 1.1e18、0.01 で 2.3。seed 12 はどちらも 13 未満。
- **基準と腕**(差は `model.score_output_init_scale=0.01` の 1 点だけ):

  | 課題 | 腕 | campaign | 対照 | seed |
  |---|---|---|---|---|
  | mirror2 | light v2、rxn 型 + 方策に今の観測 | `trysvgdlight2-mirror2-tf-svgd-hkfpobssi-v1` | 実験 37 / 38 `hkfpobs`(−165 / −239 / s12 / s13 失敗 / −209) | 10〜14 |
  | tps | light v2、rxn 型 + 直前の報酬 | `trysvgdlight2-tps-tf-svgd-hkfprsi-v1` | 実験 39 `hkfpr`(−255 / −240) | 10・11 |

- **本数**: 7 本。
- **設定とジョブ**: 生成 `scripts/hikefp_generate.py`、`config/*-hkfpobssi.json`・`config/*-hkfprsi.json`、`jobs/hikefp/`。
- **状態**: 2026-11-27、準備(コミット 704872d、木 v48、GPU で seed 13 を動かし、更新 1 の補助学習の損失 2.02・飛ばした段 0・歩幅が動くことを確認)。同日 16:13 に 7 本を投入(実験 40 の light の後ろ)。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
