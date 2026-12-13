# #93 外部ライブラリによる首位変更の再検討

[#93 の仮説と事前条件](https://github.com/kazu-dota/CASMI-2026/issues/93) に従い、外部参照の照合で同じ分子式の異性体が入れ替わった例に絞った。近い質量と似た断片を持つ別構造も高いコサイン類似度を示し得る。そこで、前後の順位を使って照合に依存した変更を識別する。

## 提出時の処理

1. [#80](https://github.com/kazu-dota/CASMI-2026/tree/42c73605f914b42c8bd03713065f85c26c9b51cf/experiments/80-guarded-fusion) と同じ処理を行い、外部照合による昇格時に類似度と昇格構造を記録する。公開処理の参照元制限、NIST 由来行の除外、質量とピーク数の判定は維持する。
2. 初期候補の `baseline_rank` が1で外部照合の直前にも1位だった構造が、12モデル融合後に2位になった場合を抽出する。照合後と最終結果の首位が一致し、上位2構造は分子式が等しく、立体情報を除いた正規化SMILESが違うことを求める。
3. 外部照合で実際に昇格した構造が最終首位と一致し、類似度が 0.80 以上 0.95 未満のときだけ元首位を1位に戻す。3位以下、候補集合、行順とIDは変更せず、書き換え前に検査する。履歴の欠損や異常時は採点用再実行で元の予測を維持する。

## 比較

| 再利用した標本 | 基準のMRR@25 | 履歴のみ | 昇格確認と保護あり | 保護ありの交換数 | 改善 / 悪化 |
|---|---:|---:|---:|---:|---:|
| #78 外部186件を #80 で再順位付け | 0.660244 | 0.684437 | 0.684437 | 13 | 9 / 0 |
| #29 val_np 250件 | 0.838545 | 0.872545 | 0.872545 | 17 | 17 / 0 |

[ハーネス出力](metrics.json) の `base` は各集合の元順位、`single` は履歴のみ、`double` は昇格確認と保護あり。[分子ごとの対応を保った比較](comparison.json) の区間は分子単位で1万回再標本化したもの（seed 93）。順位の変動はすべて1位と2位の間で、Hit@25は不変。2群の基準は異なるため合算しない。#89 と #91 の順位変更および #87 の追加候補は使わない。

元の照合処理を再実行し、外部186件で37件、val_np 250件で19件の昇格を再現した。照合後首位は保存済みのものと全件一致した。外部群の交換13件はすべて MULTIPLEX 由来の67件に集中し、ほかの119件に変更はない。天然物群と外部群に共通の正解キーはないが、両群とも仮説の探索に利用しており、学習済みモデルとの重複は未確認。独立検証とはいえない。

## 正解を参照に戻した検査

上記の評価では正解のスペクトルを外部参照から除いた。この条件は誤昇格の取り消しに有利なので、除外を解除して外部照合だけをやり直した。元首位がそのまま2位に残る場合の感度検査であり、後段を含むCVには使わない。外部群はクエリ自体が GNPS 由来なので、同じスペクトルへの一致を含む。

| 照合直後 | 昇格 | 正しい昇格 | 履歴のみで失う正解 | 保護ありで失う正解 | 保護ありで復元する正解 |
|---|---:|---:|---:|---:|---:|
| 外部186件 | 69 | 40 | 35 | 8 | 11 |
| val_np 250件 | 16 | 10 | 4 | 4 | 6 |

履歴だけで戻すと外部群の正しい昇格の大半を失う。保護ありでも両群に誤降格が残るが、照合直後の純増はそれぞれ3件と2件。非公開データで外部照合の精度や化合物の内訳が変わると逆転し得る。公開スコアが上がるという主張はせず、強い一致を保護する版だけを提出候補とする。

## Kaggle

[非公開 Notebook v1](https://www.kaggle.com/code/kazu02/casmi26-promotion-audit-93) はオフラインで #80 の入力を維持する。ローカルの生成物の SHA-256 は `9fc4710f29bdf6d0d20686b1135247a978e2d70bc492429d322100825e72cf32`。配布用400件は形式と実行の確認にのみ利用する。

## 再現

公開 [12モデル融合](https://www.kaggle.com/code/mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion) の固定版を `base` に、同版が利用する GNPS と MassBank のみを `libs` の別々のサブディレクトリに置く。#78 と #29 の保存済み `cv_out` が必要。#78 のテストは `cv_test.parquet`、#29 は `test.parquet`。#87 の `before.csv` と両集合の `truth.csv` は [#87](../87-spectrum-generation) の評価時のものを利用する。

~~~bash
art=experiments/87-spectrum-generation/artifacts
for label in ext ext_restored val_np val_np_restored
do
  source="$ext"
  if [[ "$label" == val_np* ]]; then source="$val"; fi
  uv run python -m competition.analysis.replay_promotions "$base" "$libs" "$source" "$label"
done
uv run python -m competition.analysis.promotion_audit "$art" "$ext" "$val"
uv run python -m competition.kaggle.promotion.build "$base" experiments/93-promotion-audit/artifacts/push
~~~
