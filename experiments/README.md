# 実験一覧（2026-11-09 時点）

ここでの「実験」は **1 つのまとまった比較**（1 つの問いに答える腕の組）を指す。ジョブをまとめて投入した単位ではない。
同じ run（campaign）が複数の実験に現れることがある（例: leak 比較の対照腕は予測専用比較の対照でもある）。
各ファイルに、問い・比較する腕（campaign）・課題と update 数・状態・**結果の解説へのリンク**・結論メモを置く。
解説の多くは `results/reports/`（git 管理外）にあるので、リンクは手元の作業ツリーで開く。

共通の枠組み: スコア粒子信念（energy / direct = light）× サンプラー（ULA / SVGD / SMI）を、行動 1 step の FLOPs をそろえた基準線
（GRU / RNN / 粒子フィルタ PF）と PPO で比べる。課題は mirror2（鏡像 2 軸の mountain hike、333 update）、tps（teleport 版、213）、
tagr（鬼ごっこ、距離観測、1293）、tagre（楕円距離、環境 64・粒子 64、2420）。学習は「ランダム方策の次観測予測 pretrain → PPO → 予測 → PPO …」の交互。
1 update = 全環境 128 step のロールアウト 1 回 + 16 optimizer step。seed は 10〜14。実行は math サーバー（`run1102/queue6.txt`、同時 13 本）。

| # | 実験（問い） | ファイル | 課題 | 状態 |
|---|---|---|---|---|
| 1 | サンプラーの違いは効くか（energy ULA / SVGD / SMI vs GRU / RNN / PF） | [01-sampler-energy.md](01-sampler-energy.md) | mirror2 / tps / tagr | 主要腕完走、SMI 一部待ち |
| 2 | スコアを直接出す light は energy / PF と比べてどうか | [02-light-vs-energy.md](02-light-vs-energy.md) | mirror2 / tps / tagr | 完走 |
| 3 | joint 変種（予測と PPO の同時学習）は効くか | [03-joint-variants.md](03-joint-variants.md) | mirror2 / tps / tagr | mirror2 / tps 完走、tagr 待ち |
| 4 | 連鎖の開始分布を変えれば良くなるか（param / func / prev / uniform） | [04-chain-start.md](04-chain-start.md) | mirror2 / tps / tagr / Car-Flag | param / func / prev 完走、uniform と Car-Flag は seed 10–12 完走。t = 0 を一様にする 2 腕（prev-init-u0 / uniform-init-u0、40 本）を 2026-11-14 に投入、結果待ち |
| 5 | t = 0 の尺度不一致を直せば良くなるか（prior / noanchor / flat） | [05-t0-scale.md](05-t0-scale.md) | mirror2 / tps / tagr | 完走 |
| 6 | PF 基準線の観測適合度を非線形にすると（v1 / v2 / v3 / v3b） | [06-pf-observation-function.md](06-pf-observation-function.md) | mirror2 / tps / tagr | 完走 |
| 7 | 凸な α-vector 型読み出しは TF 読み出しに勝つか | [07-alpha-readout.md](07-alpha-readout.md) | tagr / mirror2（tps 待ち） | tagr 完走、mirror2 energy-ULA 完走（全 seed 崩壊）、残り走行中 |
| 8 | 最適化器を TD3 にすると（PPO vs TD3） | [08-optimizer-td3.md](08-optimizer-td3.md) | mirror2 / tps | 完走 |
| 9 | 表現の次元を GRU に合わせると（K × D = 隠れ次元） | [09-representation-size.md](09-representation-size.md) | mirror2 / tagr | 完走 |
| 15 | 粒子数を増やせば良くなるか（K = 16 / 64 / 256 / 1024） | [15-particle-count.md](15-particle-count.md) | mirror2 / tps / tagr / Car-Flag | 投入済み（2026-11-10、tagr K1024 は GPU が空いてから） |
| 16 | 粒子の潜在次元をそろえると（PF 2 次元、light 16 次元） | [16-latent-dimension.md](16-latent-dimension.md) | mirror2 / Car-Flag | 投入済み（2026-11-10） |
| 17 | スコアの有界化と t = 0 の −x は要るか（nobound / logbound） | [17-unbounded-score.md](17-unbounded-score.md) | mirror2 / tagr / Car-Flag | nobound 投入（2026-11-10、seed 10–12 完走: 発散せず素と同帯）、logbound は不要 |
| 18 | 学習量を伸ばすと抜けるか（Car-Flag の PPO 2000 update） | [18-training-budget.md](18-training-budget.md) | Car-Flag | 投入済み（2026-11-11） |
| 19 | スコア網・方策 / 価値ヘッドを KAN にすると | [19-kan.md](19-kan.md) | mirror2 / tagr | 投入済み（2026-11-12） |
| 20 | BC 初期化 actor から PPO を再開すると保てるか / self-imitation（SIL） | [20-bc-resume-sil.md](20-bc-resume-sil.md) | tagr / Car-Flag | BC 再開 6 本投入（2026-11-12）、SIL は準備済み |
| 21 | light の curl を一定 / 増加罰則で抑えると（素の light・GRU と比較） | [21-curl-penalty.md](21-curl-penalty.md) | mirror2 / tagr | 実装・CPU 検証・設定 10 個・ジョブ 50 本を math へ投入済み、seed 10–12 の途中結果あり（2026-11-13） |
| 22 | actor の集団で探索し、最適化専用エージェントに取り込むと（部品の ON / OFF 比較） | [22-population-exploration.md](22-population-exploration.md) | Car-Flag / mirror2 / tagr | 実装・設定 42 個・light 12 腕を既定 v2 の上に作り直し（`popx2-`）、GRU 2 腕と合わせて 210 本。2026-11-15: mirror2 の seed 10–12 完走、Car-Flag 暫定。どの部品も 64 環境の素の PPO を上回らず（主因は選抜の雑音）。tagr は未着手 |
| 23 | light TF-SVGD の既定 v2（一様開始・アンカーなし・非有界）は v1 と比べてどうか | [23-light-default-v2.md](23-light-default-v2.md) | mirror2 / tps / tagr / Car-Flag | 2026-11-15: mirror2 / tps / Car-Flag の seed 10–12 完走、3 課題とも v1 より悪い（mirror2 は 2 / 3 seed 崩壊、原因はアンカーなし）。tagr 走行中 |
| 24 | 鬼の足を遅くした鬼ごっこ（tagrs）で、信念の差は出るか | [24-slow-tag.md](24-slow-tag.md) | tagrs | 2026-11-14 投入、seed 10–12 完走: PF v3 10.27 > GRU 8.08 > light v2 6.72（旋回 8.1、全状態の反発 13.7）。light v1 の 5 本を 2026-11-15 に投入 |
| 25 | 鬼の足を遅くした楕円距離の鬼ごっこ（tagres）で、信念の差は出るか | [25-slow-elliptic-tag.md](25-slow-elliptic-tag.md) | tagres | 設定 4 個・ジョブ 20 本（light v2 / light v1 / GRU / PF v3）を 2026-11-15 に投入、結果待ち |
| 26 | 観測ノイズを強くした楕円距離の鬼ごっこ（tagresn）で、信念の差は出るか | [26-noisy-slow-elliptic-tag.md](26-noisy-slow-elliptic-tag.md) | tagresn | 設定 4 個・ジョブ 20 本（light v2 / light v1 / GRU / PF v3）を 2026-11-15 に投入、結果待ち |
| 27 | 観測アンカーを毎 step の開始に入れると（と、その輸送 1 段版） | [27-anchor-every-step.md](27-anchor-every-step.md) | mirror2 / tps / Car-Flag / tagrs | 実装（`langevin_observation_anchor_steps`）・設定 16 個・ジョブ 80 本を 2026-11-15 に投入、結果待ち |
| 28 | 信念の勾配を 1 step で打ち切ると（保存した粒子から全行を同時に再生する版を含む） | [28-one-step-gradients.md](28-one-step-gradients.md) | mirror2 / tps / Car-Flag / tagrs | 実装（`belief_replay` / `prediction_replay`）・設定 24 個・ジョブ 120 本を 2026-11-15 に投入、結果待ち |
| 29 | 文献の記憶課題（速度を隠した CartPole / 振り子、bsuite の memory length）で、light は記憶を使えるようになるか | [29-literature-memory-tasks.md](29-literature-memory-tasks.md) | cpv / pdv / pdvn / ml10 / ml30 | 2026-11-16: 課題の調査・実装（`MemoryChainEnv`、振り子の `observation_clip`）・設定 33 個・ジョブ 165 本を準備し、同日 20:27 に math へ投入（木 v36）。結果待ち |
| 30 | 遷移の網の初期値を「前の雲へ戻る場」にすると（v2-initialized / v1-initialized） | [30-transition-initialisation.md](30-transition-initialisation.md) | mirror2 / tps / tagr / ml10 / ml30 / cpv / pdv | 2026-11-18: 実装（`transition_persistence_init`）・設定 14 個・ジョブ 70 本を準備。2026-11-19: 近い前粒子へ引く形（`transition_persistence_kernel`）と t = 0 を狭く始める形（`initial_score_projection_precision`）の 3 腕・ジョブ 90 本を追加、CPU の小さな PPO では v2-initialized-t0 が安定。未投入 |
| 31 | 全体を大きくし、表現の次元（256）と計算量（約 12 MFLOP）をそろえると | [31-enlarged-representation-matched.md](31-enlarged-representation-matched.md) | mirror2 / tps / tagr / ml10 / ml30 / cpv / pdv | 2026-11-18: 設定 42 個・ジョブ 210 本を準備。2026-11-19: 追加の 3 腕・ジョブ 105 本を準備。未投入 |
| 32 | 後の観測を当てる補助学習（rxn 型）で、GRU / PF v3 / light v2 はどう変わるか | [32-later-observation-prediction.md](32-later-observation-prediction.md) | mirror2 / tps | 2026-11-26: 実装（`future_prediction_steps` など）・設定 8 個・ジョブ 40 本を準備（seed 10・11 の 16 本を先に）。同日に seed 10・11 の 16 本を投入（木 v38）、15 本完了（PF v3 の tps seed 11 は失敗、再実行しない） |
| 33 | 方策を正規分布型にすると、GRU / PF v3 / light v1・v2 はどう変わるか | [33-gaussian-policy.md](33-gaussian-policy.md) | mirror2 / tps | 2026-11-26: 選択肢（`comparison.continuous_policy_kind`）・設定 8 個・ジョブ 40 本を準備し、同日 seed 10・11 の 16 本を投入（木 v39）・完走。mirror2 は崩れていた GRU / PF v3 / light v2 が −197〜−491 に改善、tps は効かない。seed 12〜14 は未投入 |
| 34 | mirror2 / tps で PPO の設定を直すと（正規分布型・時間切れの引き継ぎ・学習率 1e-3・状態によらない幅） | [34-hike-ppo-fixes.md](34-hike-ppo-fixes.md) | mirror2 / tps | 2026-11-27: 選択肢（`model.gaussian_std_mode`）・設定 8 個・ジョブ 40 本を準備し、同日 seed 10・11 の 16 本を投入（木 v40） |
| 35 | 方策と価値の網の spectral bias を減らすと（KAN 格子 16 / 入力のフーリエ特徴、実験 34 の修正つき） | [35-hike-spectral-bias.md](35-hike-spectral-bias.md) | mirror2 / tps | 2026-11-27: 選択肢（`model.input_fourier_frequencies`）・設定 16 個・ジョブ 80 本を準備し、同日 KAN の seed 10・11 の 16 本を投入（木 v41）・完走。mirror2 は GRU / PF の半分が参照方策の水準、light は −315、tps は記憶なしの水準のまま。フーリエ特徴は未投入 |
| 36 | light の信念に枠の情報が入らない問題: 方策に今の観測を渡す / 粒子の次元を増やすと | [36-light-frame-information.md](36-light-frame-information.md) | mirror2 / tps | 2026-11-27: 診断（light の信念は位置を持つが枠を捨てている）、選択肢（`ppo.belief_learning_rate`）・設定 10 個・ジョブ 50 本を準備（light v2 のみ、rxn 型の補助学習を含む 5 通り）し、同日 seed 10・11 の 20 本を投入（木 v42）・完走。tps は rxn 型で −280 → −252、mirror2 は方策に今の観測を渡した 1 本だけ −165（信念が枠を覚えた run） |
| 37 | rxn 型の補助学習の続き（予測の先 30 / 更新 3 倍 / GRU・PF / mirror2 で方策に今の観測） | [37-hike-later-observation-followup.md](37-hike-later-observation-followup.md) | mirror2 / tps | 2026-11-27: 設定 6 個・ジョブ 30 本を準備し、同日 seed 10・11 の 12 本を投入（木 v43） |
| 38 | 実験 37 で効いた組み合わせを全モデルに（tps は rxn 型 + 更新 3 倍、mirror2 は rxn 型 + 方策に今の観測） | [38-hike-rxn-all-models.md](38-hike-rxn-all-models.md) | mirror2 / tps | 2026-11-27: 設定 4 個を追加し、同日 11 本を投入（木 v44） |
| 39 | 直前の報酬を入力に足すと（`model.input_previous_reward`、各モデルの最良の設定に追加） | [39-hike-previous-reward.md](39-hike-previous-reward.md) | mirror2 / tps | 2026-11-27: 選択肢・設定 6 個・ジョブ 30 本を準備し、同日 seed 10・11 の 12 本を投入（木 v46）。tps は GRU −196 / −228・PF −220 / −229 と改善、light は変わらず |
| 40 | 後の観測の予測を全履歴に逆伝播すると（`model.future_prediction_replay=full`、実験 39 の tps に追加） | [40-hike-full-history-prediction.md](40-hike-full-history-prediction.md) | tps | 2026-11-27: 設定 3 個・ジョブ 15 本を準備し、同日 GRU と light の 4 本を投入（木 v47） |
| 41 | light v2 のスコア網を小さく初期化すると（`model.score_output_init_scale=0.01`、初期化時の粒子の発散を防ぐ） | [41-light-score-init.md](41-light-score-init.md) | mirror2 / tps | 2026-11-27: 選択肢・設定 2 個・ジョブ 10 本を準備し、同日 7 本を投入（木 v48） |
| 42 | tps でも方策と価値に今の観測を渡すと（rxn 型 + 直前の報酬に `model.policy_observation_input` を追加） | [42-tps-observation-to-actor.md](42-tps-observation-to-actor.md) | tps | 2026-11-27: 設定 3 個・ジョブ 15 本を準備し、同日 6 本を投入（木 v49） |
| 43 | light v2 の遷移の網を「前の雲へ戻る場」から始めると（実験 30 の v2-initialized / -mix を mirror2 / tps の最良の設定に追加） | [43-light-transition-init-hike.md](43-light-transition-init-hike.md) | mirror2 / tps | 2026-11-27: 診断（light の信念は tps で符号を積み上げない）、設定 4 個・ジョブ 20 本を準備し、同日 8 本を投入（木 v50） |
| 44 | 後の観測の予測を二乗誤差で学ぶと（`model.future_prediction_loss=mse`、light の記憶） | [44-future-prediction-mse.md](44-future-prediction-mse.md) | mirror2 / tps | 2026-11-27: 選択肢・設定 3 個・ジョブ 15 本を準備し、同日 6 本を投入（木 v51） |
| 45 | tps の最良の腕で PPO の予算を変えると（環境 64 / エントロピー 0 / 更新 300） | [45-tps-ppo-budget.md](45-tps-ppo-budget.md) | tps | 2026-11-27: 設定 4 個・ジョブ 20 本を準備し、同日 8 本を投入（木 v52）。GRU の環境 64 で −181 / −173、エントロピー 0 は効かない |
| 46 | 1 更新の環境数を 64 にすると（tps の PF / light、mirror2 の light、GRU の seed 12〜14） | [46-hike-64-environments.md](46-hike-64-environments.md) | mirror2 / tps | 2026-11-27: 設定 3 個・ジョブ 15 本を準備し、同日 9 本を投入（木 v52 / v53） |
| 47 | light v2 に履歴を運ぶ経路を（前の粒子から始める warm start / スコア網の幅 64） | [47-light-memory-path.md](47-light-memory-path.md) | tps | 2026-11-27: 設定 2 個・ジョブ 10 本を準備し、同日 4 本を投入（木 v53） |
| 48 | PPO の間も信念を学習させると（`model.future_prediction_freeze_belief=false`、rxn 型は維持） | [48-tps-ppo-trains-belief.md](48-tps-ppo-trains-belief.md) | tps | 2026-11-27: 設定 3 個・ジョブ 15 本を準備し、同日 6 本を投入（木 v54） |
| 49 | tps の GRU でデータをさらに増やすと（環境 256 / 環境 64 × 更新 300） | [49-tps-gru-more-data.md](49-tps-gru-more-data.md) | tps | 2026-11-27: 設定 2 個・ジョブ 10 本を準備し、同日 4 本を投入（木 v55） |
| 50 | light v2 を「積分器」として始めると（遷移の初期値 + 観測の網を小さく、潜在次元 2 / 4 / 16） | [50-light-integrator.md](50-light-integrator.md) | mirror2 / tps | 2026-11-27: 設定 7 個・ジョブ 35 本を準備し、同日 14 本を投入（木 v56） |
| 51 | 報酬入力なしで環境 64（mirror2 の悪い局所解、tps の到達） | [51-hike-no-reward-64-environments.md](51-hike-no-reward-64-environments.md) | mirror2 / tps | 2026-11-27: 設定 3 個・ジョブ 15 本を準備し、同日 12 本を投入（木 v56） |
| 52 | 優位の推定の地平を短くすると（tps の GRU、λ 0.8） | [52-tps-gae-lambda.md](52-tps-gae-lambda.md) | tps | 2026-11-27: 設定 1 個・ジョブ 5 本を準備し、同日 2 本を投入（木 v56） |
| 53 | 信念だけを長く学習させると、light は tps で記憶を作れるか（PPO の学習率 1e-8、補助学習だけ 300 更新、GRU が陽性対照） | [53-tps-belief-only.md](53-tps-belief-only.md) | tps | 2026-11-28: 設定 3 個・ジョブ 15 本を準備し、同日 6 本を投入（木 v59） |
| 54 | light v2 の記憶が最初から漏れないようにすると（遷移の初期値 p = 16、観測の網の大きさ、潜在次元、補助学習の学習率 1e-3） | [54-light-non-leaky-memory.md](54-light-non-leaky-memory.md) | mirror2 / tps | 2026-11-28: 診断（初期化の時点で前の雲の位置が 1 時刻に 0.11 しか残らない）、設定 9 個・ジョブ 45 本を準備し、同日 18 本を投入（木 v60） |
| 55 | 信念だけの学習の掃引（tps、補助学習の学習率 1e-3 のまわり: 安全弁・漏れない初期値・全履歴・潜在次元・幅・二乗誤差・段数） | [55-tps-belief-only-sweep.md](55-tps-belief-only-sweep.md) | tps | 2026-11-28: 設定 12 個・ジョブ 60 本を準備し、同日 seed 10 の 12 本を投入（木 v61） |
| 56 | 補助学習の学習率 1e-3 + 粒子の安全弁（方策も学習する設定、light v2） | [56-light-prediction-rate-with-ppo.md](56-light-prediction-rate-with-ppo.md) | mirror2 / tps | 2026-11-28: 設定 3 個・ジョブ 15 本を準備し、同日 6 本を投入（木 v62） |
| 57 | 信念への入力の標準化と、粒子の集合から混合を出す予測器（信念だけの学習、Neon の指摘） | [57-tps-belief-only-inputs-and-head.md](57-tps-belief-only-inputs-and-head.md) | tps | 2026-11-28: 選択肢 2 つ・設定 5 個・ジョブ 25 本を準備し、同日 seed 10 の 5 本を投入（木 v64） |
| 58 | 集合型の予測器を、方策も学習する設定で（light v2） | [58-light-set-head-with-ppo.md](58-light-set-head-with-ppo.md) | mirror2 / tps | 2026-11-28: 結果(成績は変わらず) |
| 59 | 更新式を変えずに記憶を学ばせる: 履歴全体の再生(light v2、信念だけ) | [59-light-memory-without-rule-change.md](59-light-memory-without-rule-change.md) | tps | 2026-11-30: 結果(第 1・2 弾とも記憶なし、履歴全体の再生は成績を約 100 下げる) |
| 60 | 直前の報酬の入力を全モデルで「あり / なし」比較(環境 64) | [60-reward-input-table.md](60-reward-input-table.md) | mirror2 / tps | 2026-11-30: seed 10・11 の結果(tps の差は主に報酬の利用、GRU +70 > PF +33 > light +17)、seed 12〜14 は待ち |
| 61 | 粒子の信念が厳密な事後分布の 2 峰を表しているか(診断、light v2 / PF v3) | [61-multimodality-probe.md](61-multimodality-probe.md) | mirror2 / tps | 2026-11-30: 結果(どちらも事後分布に沿った多峰なし、review 3 の改善版も単峰) |
| 62 | ゴール到着目標版 mirror2 / tps での全モデル比較（light v2 / GRU / PF v3 / MLP、環境 64） | [62-hike-goal-arrival.md](62-hike-goal-arrival.md) | mirror2-goal / tps-goal | 2026-12-02: 評価指標 `terminated_rate`・設定 8 個・ジョブ 40 本を準備し、木 v72 へ投入（seed 10・11 先行） |
| 10 | 楕円距離観測（能動的センシング）で信念は効くか | [10-tagre-elliptic.md](10-tagre-elliptic.md) | tagre | 2 seed 完走（FLOPs 未一致に注意） |
| 11 | 画像観測（Minecraft）で動くか | [11-minecraft.md](11-minecraft.md) | MineRL | ほぼ完走 |
| 12 | 現在観測を方策に直結すると差は埋まるか（leak 2 × 3） | [12-obs-leak.md](12-obs-leak.md) | tagr / mirror2 | seed 10〜11 完走、12〜14 待ち |
| 13 | 表現を予測だけで学び PPO から切ると（prediction_only） | [13-prediction-only.md](13-prediction-only.md) | tagr / mirror2 | seed 10〜11 完走、12〜14 待ち |
| 14 | 世界モデル（Dreamer）は同じ課題でどうか | [14-dreamer.md](14-dreamer.md) | tagr / mirror2 | 実装予定 |

補助: [analyses.md](analyses.md) — 学習を伴わない検証解析（復号、記憶切断、段数診断、Codex 監査）の一覧。

## 共通の結果ファイル

- 全 run の最新評価: [results_summary_1109.md](../results/reports/summary_2026-11-09/results_summary_1109.md)（旧版 [1107](../results/reports/codex_why_2026-11-07/results_summary_1107.md)）
- 信念ビューア（粒子・復号・run 横断表）: https://claude.ai/artifact/9DeCqi4xsok7n1VCPY5Rf3
- mirror2 の腕ごとの動きの比較（日英）: https://claude.ai/artifact/12CJkE2XUB5wLjhk8a7Zh9 （鬼ごっこの比較は信念ビューア内）
- 中間報告 PDF: [2026-11-02](../results/reports/trysvgd_interim_20261102.pdf)、[2026-11-05](../results/reports/trysvgd_interim_20261105.pdf)

## 進め方の約束

- 投入は比較表と費用（slot 時間）を出して「投入 OK」をもらってから。各実験は **seed 2 本を先に**、残りは後ろに並べる。
- 木は campaign ごとに凍結（`Belief-Score-Based-Model-vNN-日付`、sha256 一致、`.sb_overrides`）。対照腕は同じ木・同じ seed で走らせ直す。
- 実験が完走したら、そのファイルの「結果の解説」に集計と解説のリンクを追記する。
