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
- **状態**: 2026-11-27、準備(コミット 8041c94、木 v44、GPU で mirror2 の GRU / PF を短く動作確認)。同日 13:48 に 11 本を投入(`run1102/launch_h38.py`、走行中の tagres 系 9 本を後ろへ)。

## 失敗した run と直し方(2026-11-27)

- light v2 mirror2 `hkfpobs` s13: 更新 1 の rxn 型の補助学習で非有限の勾配が出て、信念の重み(Langevin の歩幅を含む)がすべて NaN になった(`future_prediction update=1 nll=nan`)。補助学習の最適化には PPO にある非有限の勾配の検査がなかった。
- PF v3 tps `hkfpu3` s11(と実験 37 の `hkfp` s11): 更新 99 の重みは有限。更新 100 の rollout で価値の網が 1 つの状態だけ symlog 空間で −121.5(普段は ±7 以内)を出し、symexp が float32 で −∞ にあふれて、正規化した優位が全部 NaN になった(異常検出で再現、`run1102/dbg/nan_pf11*.py`)。PPO の全小バッチが飛ばされて「no minibatches」で停止。
- 直し方(課題によらない、値が有限のときは振る舞いを変えない): (1) `FuturePrediction.train_on` は損失か勾配が非有限の段を飛ばし、数を `skipped_steps` として記録・ログに出す。(2) `symexp` の指数を 30 で頭打ちにする(生の値で約 1e13、`SYMEXP_MAX_LOG`)。
- 再開は「コードが変わると拒否」の設計なので、3 本は直した木で最初からやり直す。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
