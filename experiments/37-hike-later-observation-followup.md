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
- **状態**: 2026-11-27、準備(コミット 97a897a、木 v43、GPU で tps の 3 腕を短く動作確認)。同日 12:17 に seed 10・11 の 12 本を投入(`run1102/launch_h37.py`、走行中の tagres / tagresn 系 13 本を後ろへ)。所要の見込み: tps 1〜1.5 時間(更新 3 倍は 3〜4 時間)、mirror2 は 2.5 時間(64 環境は 8〜10 時間)。

## 結果の解説

途中(2026-11-27 13:40)。100 話の検証(決定的方策)、seed 10 / 11。

| 課題 | 腕 | 元の補助学習(35 / 36) | 実験 37 |
|---|---|---|---|
| tps | GRU、rxn 型 | −278 / −316 | −274 / −254 |
| tps | PF v3、rxn 型 | −272 / −295 | −255 / −243(seed 11 は 99 更新目に勾配が非有限で停止、直前のチェックポイントの値) |
| tps | light v2、rxn 型・予測先 30 | rxn 型・先 10 で −249 / −255 | −294 / −253(効かない) |
| tps | light v2、rxn 型・更新 300 回 | | 途中(200 回)で −256 / −235 |
| mirror2 | light v2、rxn 型 + 今の観測 | 観測だけ −312 / −165、rxn 型だけ −322 / −359 | **−165 / −239** |
| mirror2 | light v2、観測 + 64 環境 | | 走行中 |


- 訂正(2026-11-27 16:31): light v2 mirror2 の rxn 型 + 今の観測の値は、最終 checkpoint の直前(更新 190)のもので −170 / −232 と書いていた。更新 200 の検証は −165 / −239(run_eval.sh の取り違え、修正済み)。

## 結論メモ

- (結果待ち)
