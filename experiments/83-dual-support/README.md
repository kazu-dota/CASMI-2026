# #83 両モデル群が支持する候補への加点

## 仮説

#80 の順位融合に、追加8モデルと既存4モデルの標準化スコアの小さい方を 0〜2 に切り詰めて0.31倍した値を足す。両群が共に高く評価する候補が上位に移れば MRR@25 が上がると予想した。全モデルがある分子だけに適用し、1位と候補集合を固定する。係数は実行前に固定した。

## 結果

[検証用 v1](https://www.kaggle.com/code/kazu02/casmi26-dual-support-83-cv/versions/1) では #78 の186分子の候補を使用し、融合直前のCSVの SHA-256 は #80 のときと一致した。173分子で全モデルの出力が揃った。#80 と比較して154分子で順序が変わり、上位5件の並びが変わったのは87分子。1位が変わった分子は0件。

| 指標 | [#80](before/metrics.json) | [#83](metrics.json) |
|---|---:|---:|
| MRR@25 | 0.660244 | 0.660356 |
| Hit@5 | 151/186 | 151/186 |
| Hit@10 | 162/186 | 163/186 |

正解順位が改善した分子は6、悪化は7、同順位は173。差 +0.000112 の分子単位の対応付きブートストラップ95%区間は −0.002619 〜 +0.002667（1万回、seed 80）。方向が安定せず、#80 に対する優位性は保留。既存の外部検証標本を再利用しており、学習データとの重複は全モデルについて確認できていない。

## 再現方法

#80 の README に従って取得した公開版を base、#78 の実行出力を cv、#80 の比較検証結果を r2 に置く。Kaggle の非公開実行は scripts/gpu-run.sh を経由した。res83 は dualcv の出力で、dual は採点用候補。

~~~bash
uv run python -m competition.kaggle.guarded_fusion.dual "$WORK/base" "$WORK/dual" "$WORK/dualcv"
uv run python -m competition.kaggle.guarded_fusion.compare "$WORK/cv" "$WORK/res83/submission.csv" "$WORK/r2/submission.csv"
~~~

## 提出履歴

2026-12-12 22:43:37 JST、ユーザーの明示承認により [#83 v1](https://www.kaggle.com/code/kazu02/casmi26-dual-support-83?scriptVersionId=381576611) を1回提出。提出 ID 59756403、受付時は PENDING。比較元 #80（59731521）は COMPLETE、Public 0.532。最終選択は変更していない。
