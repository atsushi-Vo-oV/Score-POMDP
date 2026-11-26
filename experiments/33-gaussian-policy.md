# 33 方策を正規分布型にすると、GRU / PF v3 / light v1・v2 はどう変わるか

- **問い**: 方策の型だけを拡散型（5 段のノイズ除去、compare.py が score の手法・GRU・RNN・PF に固定で与えている）から正規分布型（tanh をかけた正規分布、`TanhGaussianPolicy`）に替えると、mirror2 / tps の成績はどう変わるか（ユーザー 2026-11-26 の目標「信念や真の状態が適切・学習されていても方策勾配で方策が学習できない問題を解決して、実験を行って」）。
- **背景**: [pg_2026-11-26/REPORT.md](../results/reports/pg_2026-11-26/REPORT.md)。
  - mirror2 の試験台（方策の入力を固定し、本体と同じ PPO の設定で方策と価値だけを学ぶ）では、真の状態を渡しても拡散型は −1038、正規分布型は −203。現在の観測だけ（記憶なし）でも正規分布型なら −158。本体の拡散型の run は GRU −830、light −1489 前後。
  - 小さな課題 rv では、真の状態を渡した本体の対照（oracle_state、もともと正規分布型）が 0.89〜0.92 で最適 0.979 に届かなかった。方策と価値に時刻を足すと 0.967〜0.969 になった（rv は明かす時刻が決まっている有限の課題で、最適な行動が時刻に依存するため。mirror2 / tps では時刻は足さない）。
  - これまでの「対照（oracle_state・observation_mlp）は良い、信念の手法は悪い」という比較の一部は、方策の型の違い（対照だけ正規分布型）を含んでいた。
- **新しい選択肢**: `comparison.continuous_policy_kind`（既定 `null` = これまで通り手法ごとに決める。`gaussian` / `diffusion` は比較の全手法をその型にする）。既定のときの設定は変更前と同じ（`src/tests/test_policy_kind_override.py`）。
- **変えないもの**: 信念・符号器・価値・PPO の設定・更新回数・予測の事前学習と交互学習は、各腕のいつもの設定のまま。正規分布型の log 標準偏差の範囲は既定（−5〜2）。
- **腕（campaign）**:

  | 腕 | campaign | 元の設定 |
  |---|---|---|
  | GRU | `trysvgd-<task>-gru-gauss-v1` | mirror2 は `trysvgd_mirror2_gru`、tps は `trysvgd_tps_base`（methods を gru だけに） |
  | PF v3 | `trysvgd-<task>-pf-v3-gauss-v1` | `trysvgd_<task>_pf_v3` |
  | light v2 | `trysvgdlight2-<task>-tf-svgd-gauss-v1` | `trysvgdlight2_<task>_tf-svgd`（既定の v2） |
  | light v1 | `trysvgdlight-<task>-tf-svgd-gauss-v1` | `trysvgdlight_<task>_tf-svgd`（新しい比較には v1 も並べる約束） |

  拡散型の対照は既存の run（同じ設定で方策の型だけ違う）を使う。
- **課題と本数**: mirror2（PPO 200 更新）と tps（PPO 100 更新）× 4 腕 × seed 10–14 = 40 本。先に seed 10・11 の 16 本、残りは後ろ。
- **設定とジョブ**: 生成 `scripts/gausspol_generate.py`、`config/*-gauss.json`（8 個）、`jobs/gausspol/*_s{10..14}.sh`。
- **所要時間の見積もり**（拡散型の同じ腕の実績から。正規分布型は行動 1 回の計算が軽いので、これより短いはず）: mirror2 は light 約 2.6 時間、GRU 約 1.2 時間、PF v3 約 1.7 時間、tps は light 約 1.1 時間。seed 1 本あたり約 12 GPU 時間、先の 16 本で約 24 GPU 時間。
- **動作確認**: 手元の CPU で GRU（mirror2）・light v2（mirror2）・PF v3（tps）・light v1（tps）を 1〜2 更新流し、正規分布型で学習と評価が通ることを確認。
- **状態**: 2026-11-26、選択肢・設定 8 個・ジョブ 40 本・テストを準備。同日ユーザーの投入 OK（「16 本を先頭に投入」）で seed 10・11 の 16 本を math の待ち行列の先頭に入れる（木 v39、残り 4 時間以上の走行中ジョブは後ろへ）。

## 結果の解説

未取得。

## 結論メモ

- （結果待ち）
