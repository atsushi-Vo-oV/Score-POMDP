# 43 light v2 の遷移の網を「前の雲へ戻る場」から始めると(mirror2 / tps の最良の設定に追加)

- **背景(診断、2026-11-27、`scripts/diag_tps_probe2.py`)**: tps の 100 話(seed 10)で、方策の入力から象限の符号を線形に読み出した正解率。GRU + 報酬(−196)は瞬間移動の前 0.92・移動後 6〜15 歩 0.74・16 歩以上 0.88 と、今の入力だけ(0.82 / 0.67 / 0.75)より多くを持つ。light v2 + 報酬(−255)は 0.83 / 0.64 / 0.83 で、今の入力だけ(0.82 / 0.67 / 0.82)と同じ。**light の信念は履歴から符号の情報を積み上げていない**。全履歴への逆伝播(実験 40)は GRU では効かなかった(−198 / −223 対 −196 / −228)。
- **問い**: 実験 30 で用意した遷移の網の初期値(v2-initialized: 再帰の遷移の項が `p·(前の雲の平均 − x)` から始まる、`model.transition_persistence_init`)は、長い記憶の課題で記憶の学習を速めた(小さな試験)。mirror2 / tps ではまだ GPU で試していない。light v2 の最良の設定に足すと、信念が履歴を積み上げて成績が上がるか。前の雲の平均へ寄せると多峰(tps の 4 象限、mirror2 の 4 枠)を中点にまとめる心配があるので、近い前粒子へ引く版(`model.transition_persistence_kernel`、実験 30 の v2-initialized-mix)も並べる。
- **基準と腕**(どれも課題によらない既存の選択肢、乱数を使わない初期化):

  | 課題 | 腕 | campaign | 変更 | 対照 |
  |---|---|---|---|---|
  | tps | light v2、rxn 型 + 報酬 | `trysvgdlight2-tps-tf-svgd-hkfprti-v1` | p = 4 | 実験 39 `hkfpr`(−255 / −240) |
  | tps | 同上 | `trysvgdlight2-tps-tf-svgd-hkfprtm-v1` | p = 4、c = 4(近い前粒子) | 同上 |
  | mirror2 | light v2、rxn 型 + 方策に今の観測 | `trysvgdlight2-mirror2-tf-svgd-hkfpobsti-v1` | p = 4 | 実験 37 / 38 `hkfpobs`(−165 / −239) |
  | mirror2 | 同上 | `trysvgdlight2-mirror2-tf-svgd-hkfpobstm-v1` | p = 4、c = 4 | 同上 |

- **本数**: seed 10・11 の 8 本。
- **測るもの**: 100 話の検証平均と、`scripts/diag_tps_probe2.py` の符号の読み出し(今の入力だけより上がるか)。
- **設定とジョブ**: 生成 `scripts/hikefp_generate.py`、`config/*-hkfprti.json` などの 4 個、`jobs/hikefp/`。
- **状態**: 2026-11-27、準備(コミット 0dd127c、木 v50、GPU で tps の 2 腕を 1 更新ずつ動作確認)。同日 17:46 に 8 本を投入。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
