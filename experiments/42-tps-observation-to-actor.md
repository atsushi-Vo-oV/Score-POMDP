# 42 tps でも方策と価値に今の観測を渡すと(rxn 型 + 直前の報酬に追加)

- **問い**: mirror2 では「方策と価値に今の観測も渡す」(`model.policy_observation_input`)が GRU / PF v3 を参照水準に上げた(実験 38)。tps の方策はいま信念(隠れ状態・粒子)しか見ていない。実験 39 で観測に直前の報酬を足したので、今の観測を方策と価値が直接読めば、報酬(地形の高さ)と今の観測をすぐに行動に使える。tps でも効くか。Astra(2026-11-27 午後)の案 5。実験 36 の light(元の補助学習と組み合わせ)では効かなかったが、rxn 型・報酬入力との組み合わせは未試行。
- **基準**: 実験 39 の tps の腕(rxn 型 + 直前の報酬、100 更新)。差は `model.policy_observation_input=true` の 1 点だけ。
- **腕**:

  | モデル | campaign | 対照(実験 39 `hkfpr`) |
  |---|---|---|
  | GRU | `trysvgd-tps-gru-hkfprobs-v1` | −196 / −228 |
  | PF v3 | `trysvgd-tps-pf-v3-hkfprobs-v1` | −220 / −229 |
  | light v2 | `trysvgdlight2-tps-tf-svgd-hkfprobs-v1` | −255 / −240 |

- **本数**: seed 10・11 の 6 本。
- **注意**: 方策が今の観測だけで動ける分、記憶なしの方策(観測 + 報酬)との差を見ないと「信念が役立った」とは言えない。
- **設定とジョブ**: 生成 `scripts/hikefp_generate.py`、`config/*-hkfprobs.json`(3 個)、`jobs/hikefp/`。
- **状態**: 2026-11-27、準備(コミット 8f5ef09、木 v49、GPU で 3 腕を 1 更新ずつ動作確認)。同日 16:51 に 6 本を投入(実験 41 の後ろ)。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
