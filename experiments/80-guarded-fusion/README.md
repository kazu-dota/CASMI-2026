# 1位を固定した12モデルの順位融合（#80）

[公開元](https://www.kaggle.com/code/mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion) の1位と候補集合を維持し、ライブラリ一致度が 0.80 未満で候補が3件以上の分子に限定して2位以下を並べ替える。既存4モデルの重みを45%、追加8モデルを55%とし、元の順位への加点係数は0.31。公開版の値を固定した。ID、1位、候補の内容と個数を照合し、違えば採点時には融合前のCSVを復元する。

## 検証範囲

[実験 #78](https://github.com/kazu-dota/CASMI-2026/pull/79) の外部天然物186分子を再利用した。[検証 Notebook v2](https://www.kaggle.com/code/kazu02/casmi26-replay-1212/versions/2) は保存済みの融合前候補から4モデルのスコアを再計算し、#78 の最終予測に12モデルの融合だけを適用する。比較元のCSVは #78 と SHA-256 が一致した。173分子で12モデルがそろい、124分子で上位5件の並びが変わった。1位の変更は0件。

候補生成からの再実行や標準CVは行っていない。#78 は train 外の分子を選び一部の参照スペクトルを除いたが、公開モデルの学習データとの重複は不明。隠しテストの精度や実行時間は保証できない。

## 再現

作業先はリポジトリ外に置く。公開版のファイルが変わるとビルドは停止する。Kaggle GPU ジョブは scripts/gpu-run.sh 経由で実行する。

~~~bash
kaggle kernels pull mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion -p "$WORK/base" -m
uv run python -m competition.kaggle.guarded_fusion.build "$WORK/base" "$WORK/out"
uv run python -m competition.kaggle.guarded_fusion.replay "$WORK/out" "$WORK/replay"
# cv は kazu02/casmi26-f531-cv v2 の出力、result は検証 Notebook の出力
uv run python -m competition.kaggle.guarded_fusion.compare "$WORK/cv" "$WORK/result/submission.csv"
~~~

## 結果

| 指標 | #78 の最終予測 | 12モデル融合 |
|---|---:|---:|
| MRR@25 | 0.655009 | 0.660244 |
| Hit@1 | 52.15% | 52.15% |
| Hit@5 | 79.57% | 81.18% |
| Hit@25 | 93.55% | 93.55% |

[前](before/metrics.json)・[後](metrics.json) とも評価ハーネスで計算。正解の順位が改善した分子は15、悪化は10、同じものは161。MRR@25 の差は +0.005235。分子単位で対応を維持したブートストラップ95%区間は +0.00054 〜 +0.01083（1万回、seed 80）。この標本内の不確実性だけを表す。

[提出候補 v1](https://www.kaggle.com/code/kazu02/casmi26-guarded-fusion-1212/versions/1) として保留。既存の提出は維持し、採点と最終選択は分けて判断する。

## 提出前の確認

提出用 v1 は非公開・インターネット無効・T4 で完走し、取得し直した全コードセルが生成物と一致。公開データは12分子のみ推論し残り388行は CCO の仮値。400 ID の照合と4分子の12モデル動作確認に成功した。公開実行の CSV を直接提出しない。コンペのコード提出で v1 の submission.csv を指定し、隠しデータでの再実行を使う。

## 提出履歴

2026-12-12 12:56:53 JST に、今回の例外承認を受けて v1 をコード提出した。Kaggle 提出 ID は 59731521。受付時点の状態は PENDING。最終提出の選択は変更していない。
