# 32 後の観測を当てる補助学習（rxn 型）で、GRU / PF v3 / light v2 はどう変わるか

- **問い**: 小さな課題「遅れて明かす歩行」（rv）で 2 峰の信念を学習させた補助学習（rxn 型: PPO の更新ごとに、同じ話の後の観測の分布を粒子から当てる）を、元の補助学習（次の観測だけ、ランダム行動の事前学習 + 交互学習）の代わりに使うと、mirror2 / tps で成績はどう変わるか（ユーザー 2026-11-26「rxnベースの学習方法で GRU, PF, light-svgd-v2 の大型実験での比較を優先的にできる？」）。
- **背景**: rv での結果は [REPORT.md](../results/reports/multimodal_2026-11-25/REPORT.md)、比較は [POLICY.md](../results/reports/multimodal_2026-11-25/POLICY.md)。rv で確かめたのは小課題だけで、この実験は大きな課題で効くかを見る。rv では明かされた後に 1 峰へ戻らない（rxn で 18〜71 % が割れたまま）という弱点がある。
- **新しい選択肢**（既定 0 = 使わない。使わないときの学習は変更前と bit 一致を確認済み）: `model.future_prediction_steps`（1 更新あたりの Adam 回数）、`future_prediction_max_lead`（何ステップ先まで）、`future_prediction_learning_rate`、`future_prediction_hidden`、`future_prediction_components`（GRU の混合の数）、`future_prediction_sigma_min`、`future_prediction_replay`（`stored` が既定。1 段ぶんの作り直し。`full` / `tbptt_1` は時間方向）、`future_prediction_freeze_belief`、`future_prediction_max_pairs`、`future_prediction_normalize_observations`。チェックポイントに予測器と Adam の状態を入れるので、分割実行でも再開は厳密。
- **学習の中身**:
  - PPO の 1 更新のあと、その rollout で Adam を 96 回回す（勾配の norm 10 で打ち切り）。学習率は **3 モデルとも 1e-4**（ユーザー 2026-11-26「A で ok」。rv の 2e-3（PPO 1e-3 の 2 倍）から大きく下げた。PF は 5e-4・2e-4 で次の rollout の値が非有限になって止まり、1e-4 で安定した。3 モデルで同じ値にして、学習率の違いが結果に混ざらないようにした）。勾配は 3 モデルとも、**保存した粒子・隠れ状態から 1 段だけ作り直す**（`replay=stored`、light の保存粒子の再生と同じ）。最初 GRU / PF は時間方向の完全な再生だったが、1 更新 30〜290 秒かかり PF が不安定だったので変えた。
  - 損失は、行 t の信念から同じ話の t + k（k ≤ 10）の観測を当てる対数尤度。行動 a_t … a_{t+k−1} と相対時刻 k を入力に使う（絶対時刻は使わない）。
  - 粒子ベース（light / PF）: 粒子 1 個ごとに NN が正規分布 1 つを出し、粒子の混合（PF は重みつき）の対数尤度。GRU: 隠れ状態から 16 成分の混合正規分布（粒子 16 個と数をそろえる）。
  - 観測は、これまで見た全観測の平均と標準偏差で標準化する（mirror2 は位置が 9.5、他が 0.2 と尺度が大きく違うため。rv では観測が −1〜1 だったので、この処理はなかった）。
  - PPO の間は信念を凍結し（`freeze_belief=true`）、信念は補助学習だけで動く。PPO は読み出し・方策・価値だけを学ぶ。
  - 元の補助学習（予測の事前学習 + 交互学習）は止める（予測の事前学習の環境歩数 20 万歩も使わない）。元の腕とは、環境の歩数の使い方が違う点に注意。
- **腕（campaign）**:

  | 腕 | campaign | 備考 |
  |---|---|---|
  | GRU | `trysvgd-<task>-gru-fp-v1` | tps の GRU は `trysvgd_tps_base` の設定（methods を gru だけに） |
  | PF v3 | `trysvgd-<task>-pf-v3-fp-v1` | 粒子ごとの NN、重みつき混合 |
  | light v2 | `trysvgdlight2-<task>-tf-svgd-fp-v1` | 既定の v2 |
  | light v2 + 混合の初期値 | `trysvgdlight2-<task>-tf-svgd-mix-fp-v1` | rv の rxn と同じ遷移の初期値（`transition_persistence_init` 4、`kernel` 4） |

  元の補助学習の比較は、既存の `trysvgd-<task>-gru-v1` などを使う（元の腕は事前学習つき）。
- **課題と本数**: mirror2（PPO 200 更新）と tps（PPO 100 更新）× 4 腕 × seed 10–14 = 40 本。先に seed 10・11 の 16 本、残りは後ろ。
- **設定とジョブ**: 生成 `scripts/futurepred_generate.py`、`config/*-fp.json`（8 個）、`jobs/futurepred/*_s{10..14}.sh`、テスト `src/tests/test_future_prediction.py`。
- **計測（2026-11-26、共有 GPU）**: 1 更新あたり light 11〜26 秒、GRU 5〜12 秒、PF v3（tps）12〜16 秒。mirror2（200 更新）で light 1.5 時間、GRU 40 分、PF 50 分ほどの見積もり（待ち行列の混み具合で変わる）。
- **安定性**: PF v3 は学習率 5e-4・2e-4 で更新 2〜3 で停止した（原因: 補助学習の 1 段では有限だが、次の rollout の連続適用で粒子が発散）。1e-4 で 30 更新の予備試験を 2026-11-26 に実施（結果は下）。
- **注意**:
  - GPU の `belief_cuda_graphs` と、PPO 中に信念の `requires_grad` を切る処理の組み合わせは、math の GPU で 3 更新の動作を確認済み。
  - 予測器は訓練でだけ使う。行動には影響しない（行動 1 回の計算量は変わらない）。
- **状態**: 2026-11-26、実装・設定 8 個・ジョブ 40 本・テストを準備。未投入（GPU での所要時間を測ってから、パラメータ表と費用を示して投入 OK 待ち）。

## 結果の解説

未取得。

## 結論メモ

- （結果待ち）
