# 44 後の観測の予測を二乗誤差で学ぶと(light の記憶)

- **背景**: tps の light v2 の方策の入力は、どの変種でも象限の符号を今の入力だけと同じ程度しか知らない(実験 43 の読み出しの表)。全履歴への逆伝播(実験 40)も、遷移の網の初期値(実験 43)も効かなかった。以前の小さな試験(記憶の鎖、2026-11-18、`results/reports/nocarry_2026-11-18/`)では、予測の損失を混合ガウスの対数尤度から二乗誤差に変えるだけで、素の light でも履歴の積み上げを学んだ(t = 9 で 0.97 / 0.95、対数尤度では 0.65 / 0.73)。対数尤度では予測の幅が不確かさを吸収できるので、信念に情報を持たせる勾配が弱まる、という見立て。
- **選択肢(本体、opt-in)**: `model.future_prediction_loss`(既定 `"nll"` = これまでどおり)。`"mse"` は、粒子ごとの平均(重みつき)/ 混合の成分の平均の重みつき和を予測の平均とし、標準化した後の観測との二乗誤差の半分を損失にする。幅の出力は使わない。`src/sb_pomdp/future_prediction.py` の `FuturePredictor.mean_prediction`。ログの `future_prediction ... nll=` はこのとき二乗誤差の値。
- **腕**(差は損失の形だけ):

  | 課題 | 腕 | campaign | 対照 |
  |---|---|---|---|
  | tps | light v2、rxn 型 + 報酬 | `trysvgdlight2-tps-tf-svgd-hkfprmse-v1` | 実験 39 `hkfpr`(−255 / −240) |
  | tps | GRU、rxn 型 + 報酬 | `trysvgd-tps-gru-hkfprmse-v1` | 実験 39 `hkfpr`(−196 / −228) |
  | mirror2 | light v2、rxn 型 + 方策に今の観測 | `trysvgdlight2-mirror2-tf-svgd-hkfpobsmse-v1` | 実験 37 / 38 `hkfpobs`(−165 / −239) |

- **本数**: seed 10・11 の 6 本。
- **測るもの**: 100 話の検証平均と、`scripts/diag_tps_probe2.py` の符号の読み出し(light が今の入力だけを超えるか)。
- **設定とジョブ**: 生成 `scripts/hikefp_generate.py`、`config/*-hkfprmse.json`・`config/*-hkfpobsmse.json`、`jobs/hikefp/`。
- **状態**: 2026-11-27、準備(コミット 02e56da、木 v51、GPU で tps の 2 腕を 1 更新ずつ動作確認)。同日 19:10 に 6 本を先頭へ投入。

## 結果の解説

100 話の検証(2026-11-27 20:31)。

| 課題 | 腕 | 対照(対数尤度) | 二乗誤差 |
|---|---|---|---|
| mirror2 | light v2、rxn 型 + 方策に今の観測 | −165 / −239 | **−170 / −155** |
| tps | light v2、rxn 型 + 報酬 | −255 / −240 | −246 / −235 |
| tps | GRU、rxn 型 + 報酬 | −196 / −228 | −207 / −233 |

- mirror2 の light v2 は両 seed とも参照(−153)の近くになった。seed 12〜14 を投入(木 v51、20:32)。seed 13 は初期化の時点で粒子が発散する seed(実験 38 / 41)。
- tps の light はわずかな改善、GRU は変わらないか少し悪い。

## 結論メモ

- (結果待ち)
