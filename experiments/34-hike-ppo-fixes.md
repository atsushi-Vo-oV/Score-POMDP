# 34 mirror2 / tps で PPO の設定を直すと、GRU / PF v3 / light v1・v2 はどう変わるか

- **問い**: 真の状態の対照で見つけた PPO(Proximal Policy Optimization)の直し方を、信念を学習する 4 つの腕に当てると、mirror2 / tps の成績はどう変わるか(ユーザー 2026-11-27「mirror2/tpsが到達できないのを修正して」)。
- **背景**: [HIKE.md](../results/reports/pg_2026-11-26/HIKE.md)。真の状態(mirror2 は枠つき)を渡した本体の対照は、元の設定だと mirror2 −976 / −854、tps −294 / −296 で、状態が完全に分かる場合の最適(−94 / −98)から遠かった。下の 4 つを直すと mirror2 −100 / −101、tps −134 / −137。GRU(CPU で確認)は mirror2 −146 / −139(部分観測の参照方策 −153 より上)、tps −278 / −267(記憶なしの水準のまま)。
- **変えるもの**(各腕のいつもの設定から):
  - `comparison.continuous_policy_kind = "gaussian"`(拡散型 → 正規分布型、実験 33)
  - `ppo.bootstrap_on_truncation = true`(時間切れで最後の状態の価値を引き継ぐ)
  - `ppo.learning_rate = 0.001`(2.5e-4 から)
  - `model.gaussian_std_mode = "parameter"`、`model.gaussian_log_std_init = 0.0`(新しい選択肢。正規分布型の幅を状態によらない学習パラメータにし、初期の log 標準偏差を 0 にする。既定 "network" はこれまで通り網が状態ごとに出す)
- **変えないもの**: 信念・符号器・価値・予測の事前学習と交互学習・更新回数・環境数。
- **注意**: light の学習率 1e-3 は信念の学習にも同じ値が効く(PPO の optimizer は 1 つ)。不安定になる恐れがある。
- **腕(campaign)**: `trysvgd-<task>-gru-hikefix-v1`、`trysvgd-<task>-pf-v3-hikefix-v1`、`trysvgdlight2-<task>-tf-svgd-hikefix-v1`、`trysvgdlight-<task>-tf-svgd-hikefix-v1`。比較の相手は実験 33(正規分布型だけ)と、その前の拡散型の run。
- **課題と本数**: mirror2(200 更新)・tps(100 更新)× 4 腕 × seed 10–14 = 40 本。先に seed 10・11 の 16 本。
- **設定とジョブ**: 生成 `scripts/hikefix_generate.py`、`config/*-hikefix.json`(8 個)、`jobs/hikefix/*_s{10..14}.sh`、テスト `src/tests/test_gaussian_std_mode.py`。
- **費用の見積もり**: 実験 33 と同じ程度(seed 1 本あたり約 12 GPU 時間、先の 16 本で約 24 GPU 時間)。
- **状態**: 2026-11-27、選択肢・設定・ジョブ・テストを準備(コミット 28f6bd5、木 v40)。GPU で light 2 腕を 6 更新だけ動かし、学習率 1e-3 でも非有限にならないことを確認。同日ユーザーの投入 OK で seed 10・11 の 16 本を math の先頭に投入(走行中の tagres / tagresn 系 12 本を後ろへ、`run1102/launch_hf.py`)。light v2 の mirror2 seed 11 は予測の事前学習中(35 更新目)に非有限になって失敗。seed 10 は私の誤操作で 127 更新目に一度止め、latest.pt から再開した。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
