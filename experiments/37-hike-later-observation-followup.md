# 37 rxn 型の補助学習の続き: 予測の先を 30 ステップ / 更新 3 倍 / GRU・PF にも / mirror2 で方策に今の観測

- **問い**: 実験 36 で tps の light v2 は rxn 型の補助学習(後の観測を 10 ステップ先まで当てる、実験 32)で −280 → −252 になり、初めて記憶なしの水準を抜けた。mirror2 は、方策に今の観測を渡して信念が枠を覚えた 1 本だけが −165 に届いた。これを伸ばせるか。
- **基準**(全腕): 実験 36 の設定(正規分布型・状態によらない幅・時間切れの引き継ぎ・学習率 1e-3・信念だけ 2.5e-4・KAN 格子 16)。
- **腕**:

  | 課題 | 腕 | 変更 | campaign |
  |---|---|---|---|
  | tps | light v2 | rxn 型、予測の先 30 ステップ(正しいモデルの粒子フィルタでも、瞬間移動の後に符号が分かるのは 10〜30 歩後) | `trysvgdlight2-tps-tf-svgd-hkfpl30-v1` |
  | tps | light v2 | rxn 型、更新 300 回(100 から) | `trysvgdlight2-tps-tf-svgd-hkfpu3-v1` |
  | tps | GRU | rxn 型(16 成分の混合正規分布) | `trysvgd-tps-gru-hkfp-v1` |
  | tps | PF v3 | rxn 型 | `trysvgd-tps-pf-v3-hkfp-v1` |
  | mirror2 | light v2 | rxn 型 + 方策と価値に今の観測 | `trysvgdlight2-mirror2-tf-svgd-hkfpobs-v1` |
  | mirror2 | light v2 | 元の補助学習 + 方策と価値に今の観測 + 64 環境(1 更新のデータ 4 倍、更新回数は同じ) | `trysvgdlight2-mirror2-tf-svgd-hkobs64-v1` |

- **本数**: 6 腕 × seed 10–14 = 30 本。先に seed 10・11 の 12 本。
- **設定とジョブ**: 生成 `scripts/hikefp_generate.py`、`config/*-hk{fpl30,fpu3,fp,fpobs,obs64}.json`(6 個)、`jobs/hikefp/*_s{10..14}.sh`。
- **状態**: 2026-11-27、準備。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
