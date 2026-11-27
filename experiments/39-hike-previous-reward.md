# 39 直前の報酬を入力に足すと(tps / mirror2、GRU・PF v3・light v2)

- **問い**: 方策と信念は、観測と前の行動だけを見ており、受け取った報酬を履歴として使っていない。部分観測の課題では、報酬も状態についての情報になる(mirror2 / tps では地形の高さ)。直前のステップの報酬を観測の 1 成分として足すと、信念と方策は良くなるか。Astra(2026-11-27)の指摘「観測された報酬を履歴入力に使っていない」による。
- **選択肢(本体、opt-in)**: `model.input_previous_reward`(既定 false)。true なら、どの課題・どの手法でも観測の末尾に「その観測を出したステップの報酬」を 1 成分足す。ランダム行動 32 話(固定 seed)の報酬の平均・標準偏差で標準化し、話の最初は 0。学習に使う報酬そのものは変えない。真の状態の特徴(oracle)には足さない。`envs.py` の `PreviousRewardEnv` / `make_model_env`(フーリエ特徴と同じ包み)。課題によらない一般的な入力の追加で、課題の知識は使わない。
- **注意**: 部分観測の参照方策(mirror2 −153、tps −177)は報酬を使っていないので、報酬を入力に使う腕はそれより多くの情報を持つ。参照との比較は「到達したか」の目安にとどめる。
- **基準**: 各モデルのこれまでの最良の設定(実験 36〜38)。正規分布型・状態によらない幅・時間切れの引き継ぎ・学習率 1e-3・信念だけ 2.5e-4・KAN 格子 16・rxn 型の補助学習(10 ステップ先まで)。mirror2 は方策と価値に今の観測も渡す。
- **腕**(対照は既存の run、差は `model.input_previous_reward` の 1 点だけ):

  | 課題 | 腕 | campaign | 対照 | 更新 |
  |---|---|---|---|---|
  | tps | light v2 | `trysvgdlight2-tps-tf-svgd-hkfpr-v1` | 実験 36 `hkfp`(−249 / −255) | 100 |
  | tps | GRU | `trysvgd-tps-gru-hkfpr-v1` | 実験 37 `hkfp`(−274 / −254) | 100 |
  | tps | PF v3 | `trysvgd-tps-pf-v3-hkfpr-v1` | 実験 37 `hkfp`(−255 / s11 は失敗、やり直し中) | 100 |
  | mirror2 | light v2 | `trysvgdlight2-mirror2-tf-svgd-hkfpobsr-v1` | 実験 37 / 38 `hkfpobs`(−170 / −232 / s14 −209) | 200 |
  | mirror2 | GRU | `trysvgd-mirror2-gru-hkfpobsr-v1` | 実験 38 `hkfpobs`(−155 / −145) | 200 |
  | mirror2 | PF v3 | `trysvgd-mirror2-pf-v3-hkfpobsr-v1` | 実験 38 `hkfpobs`(−162 / −172) | 200 |

- **本数**: seed 10・11 の 12 本(seed 12〜14 は後で)。
- **設定とジョブ**: 生成 `scripts/hikefp_generate.py`、`config/*-hkfpr.json`・`config/*-hkfpobsr.json`(6 個)、`jobs/hikefp/`。
- **状態**: 2026-11-27、準備。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
