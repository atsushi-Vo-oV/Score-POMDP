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

seed 10・11 の 16 本は 2026-11-26 に完走。100 話の検証(全 run 共通の環境 seed、決定的方策)の平均 ± 標準誤差。拡散型は既存の同じ設定の run(GRU `trysvgd-<task>-base-v2`、PF v3 `trysvgd-<task>-pf-v3`、light v2 `trysvgdlight2-<task>-tf-svgd-v1`、light v1 は mirror2 `-ctl-v1`・tps `-joint-v1`)。詳しくは [SOLUTION.md](../results/reports/pg_2026-11-26/SOLUTION.md)。

| 課題 | 腕 | 拡散型 s10 | s11 | 正規分布型 s10 | s11 |
|---|---|---|---|---|---|
| mirror2 | GRU | −692.9 ± 71.0 | −1951.3 ± 4.6 | **−413.0 ± 3.3** | **−196.5 ± 8.3** |
| mirror2 | PF v3 | −1765.0 ± 30.6 | −1658.6 ± 33.0 | **−323.2 ± 13.5** | **−323.2 ± 13.0** |
| mirror2 | light v2 | −1651.0 ± 31.9 | −789.4 ± 45.6 | **−340.7 ± 11.4** | **−491.1 ± 25.7** |
| mirror2 | light v1 | −397.9 ± 6.5 | −324.4 ± 12.7 | −360.1 ± 11.8 | −335.7 ± 13.4 |
| tps | GRU | −293.9 ± 5.9 | −296.8 ± 6.0 | −341.6 ± 7.4 | −341.2 ± 7.5 |
| tps | PF v3 | −318.1 ± 6.8 | −342.1 ± 8.8 | −266.2 ± 7.5 | −365.4 ± 7.2 |
| tps | light v2 | −291.6 ± 5.3 | −327.5 ± 8.6 | −284.8 ± 6.3 | −316.7 ± 7.3 |
| tps | light v1 | −295.6 ± 5.8 | −284.7 ± 5.4 | −325.3 ± 8.3 | −342.7 ± 6.3 |

## 結論メモ

- mirror2: 方策を正規分布型にするだけで、崩れていた腕(GRU・PF v3・light v2、拡散型で −690〜−1950)が −197〜−491 になった。崩れていなかった light v1 は同程度。mirror2 の主因が拡散型の方策だった、という試験台の推定と合う。
- tps: 効かない(平均 −306 → −323、腕で上下)。tps は真の状態の対照(正規分布型)でも −255 で、別の原因。
- 残りの seed 12〜14(24 本)は未投入。
