# 35 方策と価値の網の spectral bias を減らすと(KAN / 入力のフーリエ特徴)、mirror2 / tps の 4 腕はどう変わるか

- **問い**: 実験 34 の PPO の修正(正規分布型・時間切れの引き継ぎ・学習率 1e-3・状態によらない幅)に、網が細かい形を学びにくい性質(spectral bias)への一般的な対策を 1 つ足すと、GRU / PF v3 / light v2 / light v1 の mirror2 / tps の成績はどう変わるか(ユーザー 2026-11-27「opt-in で実装して。KAN もスペクトルバイアスが小さいと思うので試せる？」)。
- **背景**: [HIKE.md](../results/reports/pg_2026-11-26/HIKE.md)。tps は真の状態を渡しても PPO が −134 で止まり(最適 −97)、原因は方策がなめらかすぎること。課題によらない対策として、本体の真の状態の対照で KAN(格子 16)−119 / −119、入力のフーリエ特徴 −126 / −121。GRU(tps)は KAN −247 / −241、フーリエ特徴 −255 / −237(なし −267 / −278)。試験台でも KAN(格子 16)は信念や観測の入力で 5〜16 良くなった。
- **腕(2 通り × 4 モデル × 2 課題)**。すべて実験 34 の修正 4 点つき:
  - `hikekan`: `model.head_network_kind = model.trunk_network_kind = "kan"`、`model.kan_grid_size = 16`(本体の既存の KAN。B スプライン 3 次、範囲 ±3、パラメータ数を MLP に合わせる)
  - `hikeff`: `model.input_fourier_frequencies = [1, 2, 4]`(新しい選択肢。観測と真の状態の特徴を、ランダム行動 32 話の統計で標準化し、sin / cos(kπz/3) を足す。全課題で同じ手順・同じ周波数。信念の粒子や隠れ状態には当てない)
  - campaign: `<腕>-<task>-<variant>-v1`(例 `trysvgdlight2-mirror2-tf-svgd-hikekan-v1`)
- **比較の相手**: 実験 34(修正 4 点だけ)、実験 33(正規分布型だけ)、元の拡散型。
- **課題と本数**: mirror2(200 更新)・tps(100 更新)× 4 モデル × 2 通り × seed 10–14 = 80 本。先に seed 10・11 の 32 本。
- **設定とジョブ**: 生成 `scripts/hikeenc_generate.py`、`config/*-hikekan.json`・`*-hikeff.json`(16 個)、`jobs/hikeenc/*_s{10..14}.sh`、テスト `src/tests/test_input_fourier.py`。
- **注意**: light v2 は実験 34 で学習率 1e-3 のとき mirror2 seed 11 が予測の事前学習中に非有限になった。KAN は計算が重い(試験台で MLP の約 3 倍の時間)。
- **状態**: 2026-11-27、選択肢・設定・ジョブ・テストを準備(コミット f3bb63b、木 v41)。本体の GRU でフーリエ特徴が mirror2 を大きく悪化させた(−311 / −331、MLP −150 / −135)ため、ユーザーの判断で **KAN(`hikekan`)の seed 10・11 の 16 本だけ**を同日 05:47 に投入(`run1102/launch_hk.py`、走行中の tagres / tagresn 系 13 本を後ろへ)。フーリエ特徴の 16 本(`hikeff`)は未投入。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
