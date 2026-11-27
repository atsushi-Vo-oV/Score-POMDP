# 46 1 更新の環境数を 64 にすると(PF・light にも広げる)

- **背景**: 実験 45 で、tps の GRU(rxn 型 + 直前の報酬 + 方策に今の観測)は環境 16 → 64(1 更新のデータ 4 倍、更新数は同じ 100)で −205 / −199 → **−181 / −173** になった(報酬なしの参照 −177 の水準、報酬ありの参照は −152)。エントロピー 0 は −214 / −201 で効かない。
- **問い**: 環境 64 は PF v3・light v2 にも効くか。tps の GRU の効果は seed 12〜14 でも出るか。mirror2 の light(seed でばらつく)は安定するか。
- **腕**(差は環境 64・小バッチ 2048・総ステップ 4 倍の 1 点):

  | 課題 | モデル | campaign | 対照 | seed |
  |---|---|---|---|---|
  | tps | GRU | `trysvgd-tps-gru-hkfprobs64-v1`(実験 45 の腕) | 実験 42 `hkfprobs` | 12〜14 |
  | tps | PF v3 | `trysvgd-tps-pf-v3-hkfprobs64-v1` | 実験 42 `hkfprobs`(−227 / −215) | 10・11 |
  | tps | light v2(小さな初期化) | `trysvgdlight2-tps-tf-svgd-hkfprsi64-v1` | 実験 41 `hkfprsi`(−224 / −229) | 10・11 |
  | mirror2 | light v2(rxn 型 + 観測 + 報酬) | `trysvgdlight2-mirror2-tf-svgd-hkfpobsr64-v1` | 実験 39 `hkfpobsr`(−245 / −142) | 10・11 |

- **本数**: 9 本。
- **注意**: 環境のステップ数も 4 倍(同じステップ数の比較ではない)。
- **設定とジョブ**: 生成 `scripts/hikefp_generate.py`、`config/*-hkfprobs64.json` など、`jobs/hikefp/`。
- **状態**: 2026-11-27、準備(コミット ae5274e、木 v53、GRU の seed 12〜14 は実験 45 と同じ木 v52)。同日 20:08 に 9 本を投入(走行中の tagres 系 7 本を後ろへ)。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
