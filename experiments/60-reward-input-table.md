# 60 直前の報酬の入力を、全モデルで「あり / なし」比較する(環境 64)

- **報酬の入れ方**: `model.input_previous_reward = true` のとき、環境の観測ベクトルの末尾に「その観測を生んだ step で受け取った報酬」(課題ごとの平均と標準偏差で標準化、リセット直後は 0)を 1 次元足す(`src/sb_pomdp/envs.py` の `PreviousRewardEnv`)。観測そのものが 1 次元増えるので、GRU・PF v3・light v2 のどれにも同じ形で入る。信念のモデルへの入力になるほか、`policy_observation_input = true` なら方策も今の観測としてこれを読む。後の観測の予測(rxn)の目標も観測全体なので、報酬の予測も補助学習に含まれる。
- **定式化上の注意**: 観測核は O(o | s′, a) の形だが、報酬は R(s, a, s′) のように遷移前の状態にも依存するので、報酬を足した観測は p(o, r | s, a, s′) となり、この形に収まらない。状態を s̃_t = (s_t, s_{t−1}) に広げたモデルとみなせば観測核の形とマルコフ性は保たれるが、PF v3 と light v2 は「今の粒子での観測の尤度 / スコア」の作りなので、粒子が前の状態の情報を持つ必要がある(light が前時刻の情報を持ち越せないことと、light だけ報酬の効果が小さいことは整合する。未検証の推測)。
- **背景**: 環境 64 で、報酬の「あり / なし」がそろっていないマスがある。
- **腕**(新しく足す 5 つ、既存の腕との組で比較):

  | 課題 | モデル | 報酬あり | 報酬なし |
  |---|---|---|---|
  | mirror2 | GRU | **`trysvgd-mirror2-gru-hkfpobsr64-v1`** | `hkfpobs64`(実験 51、−145.3) |
  | mirror2 | PF v3 | **`trysvgd-mirror2-pf-v3-hkfpobsr64-v1`** | `hkfpobs64`(実験 51、−154) |
  | mirror2 | light v2 | `hkfpobsr64`(実験 46、−149.1) | **`trysvgdlight2-mirror2-tf-svgd-hkfpobs64-v1`** |
  | tps | GRU | `hkfprobs64`(実験 45 / 46、−182.1) | `hkfpobs64`(実験 51、−247.4、2 seed) |
  | tps | PF v3 | `hkfprobs64`(実験 46、−202.1) | **`trysvgd-tps-pf-v3-hkfpobs64-v1`** |
  | tps | light v2 | `hkfprsi64`(実験 46、−220.1) | **`trysvgdlight2-tps-tf-svgd-hkfpsi64-v1`** |

- **本数**: 新しい 5 腕 × seed 10〜14 = 25 本。seed 10・11 を先に、seed 12〜14 は後ろに入れる。
- **注意**: tps の報酬ありの腕は方策にも観測を入れる(`policy_observation_input`)。報酬なしの tps light は報酬ありの腕(`fprsi64`)と同じく方策に観測を入れない。比べるのは各行の左右だけ。
- **状態**: 2026-11-29、準備。

## 結果の解説

未取得。

## 結論メモ

- (結果待ち)
