# 38 実験 37 で効いた組み合わせを全モデルに: tps は rxn 型 + 更新 3 倍、mirror2 は rxn 型 + 方策に今の観測

- **背景**: 実験 37(100 話の検証、seed 10 / 11)。tps では rxn 型の補助学習(後の観測を 10 ステップ先まで当てる)が GRU(−274 / −254)・PF v3(−255 / −243)・light v2(−249 / −255)のどれにも効いた(元の補助学習は −272〜−316)。light v2 の更新 3 倍は途中(200 / 300)で −257 / −242。mirror2 の light v2 は「rxn 型 + 方策と価値に今の観測」で −170 / −232(観測だけ −312 / −165、rxn 型だけ −322 / −359)。
- **基準**: 実験 36・37 と同じ(正規分布型・状態によらない幅・時間切れの引き継ぎ・学習率 1e-3・信念だけ 2.5e-4・KAN 格子 16)。
- **腕**:

  | 課題 | 腕 | 変更 | campaign | seed |
  |---|---|---|---|---|
  | tps | GRU | rxn 型、更新 300 回 | `trysvgd-tps-gru-hkfpu3-v1` | 10・11 |
  | tps | PF v3 | rxn 型、更新 300 回 | `trysvgd-tps-pf-v3-hkfpu3-v1` | 10・11 |
  | mirror2 | GRU | rxn 型 + 方策と価値に今の観測 | `trysvgd-mirror2-gru-hkfpobs-v1` | 10・11 |
  | mirror2 | PF v3 | rxn 型 + 方策と価値に今の観測 | `trysvgd-mirror2-pf-v3-hkfpobs-v1` | 10・11 |
  | mirror2 | light v2 | 実験 37 の `hkfpobs` の残りの seed | `trysvgdlight2-mirror2-tf-svgd-hkfpobs-v1` | 12・13・14 |

- **本数**: 11 本(GRU / PF の seed 12〜14 は後で)。
- **設定とジョブ**: 生成 `scripts/hikefp_generate.py`(実験 37 と同じ)、`config/trysvgd_<task>_<gru|pf_v3>-hk<fpu3|fpobs>.json`(4 個)、`jobs/hikefp/`。
- **状態**: 2026-11-27、準備。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
