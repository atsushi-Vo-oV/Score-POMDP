# 59 更新式を変えずに記憶を学ばせる: 履歴全体の再生(light v2、信念だけ、tps)

- **方針**(2026-11-28 のユーザー指示): SVGD の更新式は変えないまま、学習の側で light v2 の信念に記憶を学ばせることを目標にする。更新式を変える腕(刻み幅の固定、カーネルの正規化など)は参考扱いにする。
- **背景**: 信念だけの学習(PPO の学習率 1e-8)で、補助学習の損失は、予測の step を 4 倍にした腕 `fprbxs4` で −0.87(GRU は −0.88〜−0.92)、集合型の予測器で −1.35 まで下がる。それでもテレポートの後の符号の読み出しは、4 腕(`fprbxs4` / `fprbxlr3` / `fprbxclip` / `fprbxp8s1`)とも 0.53 前後で、今の入力だけ(0.53)と同じ(2026-11-28 10:39 のプローブ、GRU は 0.66)。標準の補助学習は保存済みの粒子から 1 step 分しか勾配を流さない(`future_prediction_replay = "stored"`)。そのため、過去の情報を残すことに直接の信号がかからない。
- **問い**: 補助学習の勾配を履歴全体に流すと(`future_prediction_replay = "full"`)、更新式のままで信念に記憶ができるか。
- **腕**(実験 55 の `fprbxclip` = 学習率 1e-3 + 安全弁 ±30 との差):

  | 腕 | 変更 | campaign |
  |---|---|---|
  | `fprbxfull`(実験 55 で準備済み) | 履歴全体の再生、更新 100 | `trysvgdlight2-tps-tf-svgd-hkfprbxfull-v1` |
  | `fprbzfull3` | 同上、更新 300 | `trysvgdlight2-tps-tf-svgd-hkfprbzfull3-v1` |
  | `fprbzfullset` | 同上 + 集合型の予測器、更新 100 | `trysvgdlight2-tps-tf-svgd-hkfprbzfullset-v1` |

- **判定**: 損失ではなく、プローブ(`diag_tps_pfsame.py --stochastic`)の「belief itself (raw)」行で、テレポートの後の符号の読み出しが今の入力だけ(0.53)を超えるかどうかで判断する。
- **参考扱い**: `fprbxa8p4full`(刻み幅 0.8 の固定 + 履歴全体の再生)は、全 step が NaN になった(更新 50 までに 4689 step を飛ばした)。2026-11-28 09:20 に止め、キューから外した。
- **状態**: 2026-11-28、準備。`fprbxfull` の seed 10 は、更新 48 の時点で損失 −0.18(NaN なし)。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
