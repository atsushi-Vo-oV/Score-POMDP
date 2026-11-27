# 40 後の観測の予測を全履歴に逆伝播すると(tps、GRU・light v2・PF v3)

- **問い**: rxn 型の補助学習(後の観測を 10 ステップ先まで当てる)は、これまで `model.future_prediction_replay="stored"` だった。過去の信念(粒子・隠れ状態)を収集時の値のまま定数として使い、最後の 1 段だけを再計算する。つまり「先を当てる」学習の勾配が、過去の情報を保持する処理まで戻らない(`src/sb_pomdp/ppo.py` の stored 再生、`src/sb_pomdp/future_prediction.py` の `recurrent_future_states`)。予測の先を 30 にしても、更新を 3 倍にしても改善しなかったことと合う。Astra(2026-11-27 午後の相談)の最有力の指摘。既存の選択肢 `full`(全履歴を時刻順に再生して逆伝播)にすると、tps の信念は良くなるか。
- **基準**: 実験 39 の tps の腕(rxn 型 + 直前の報酬の入力、100 更新)。差は `model.future_prediction_replay`(stored → full)の 1 点だけ。PPO の間は信念を凍結する(従来どおり)。
- **腕**:

  | モデル | campaign | 対照(実験 39 `hkfpr`) | 1 更新の時間(GPU 混雑時) |
  |---|---|---|---|
  | GRU | `trysvgd-tps-gru-hkfprf-v1` | −196 / −228 | 約 50 秒(stored の約 5 倍) |
  | light v2 | `trysvgdlight2-tps-tf-svgd-hkfprf-v1` | −255 / −240 | 約 380 秒(stored の約 4 倍) |
  | PF v3 | `trysvgd-tps-pf-v3-hkfprf-v1` | −220 / −229 | 約 470 秒(GRU で効果が見えたら投入) |

- **本数**: GRU と light の seed 10・11 の 4 本を先に。PF は後で。
- **設定とジョブ**: 生成 `scripts/hikefp_generate.py`、`config/*-hkfprf.json`(3 個)、`jobs/hikefp/`。
- **状態**: 2026-11-27、準備(コミット d2aec69、木 v47、GPU で GRU を 1 更新動作確認)。同日 16:09 に GRU と light の 4 本を投入。

## 結果の解説

100 話の検証。

| モデル | stored(実験 39) | full(この実験) |
|---|---|---|
| GRU | −196 / −228 | −198 / −223 |
| light v2 | −255 / −240 | 走行中 |

- GRU では全履歴への逆伝播は効かない。GRU の隠れ状態は stored の 1 段の再計算でも履歴を積み上げている(実験 43 の診断: 符号の読み出しが今の入力だけより高い)。

## 結論メモ

- (結果待ち)
