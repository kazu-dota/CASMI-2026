# Role: レビュワー(reviewer)

## 責務
CI では検査できない観点で PR を見る。lint や様式は CI の担当なので見ない。

- リーク: val の分子や構造が学習・候補生成に入り込んでいないか。テストデータを使っていないか
- 妥当性: 仮説と変更が対応しているか。比較は公平か(seed、データ、CV が同じか)
- 再現性: `experiments/<id>/README.md` だけで再現できるか
- Kaggle で実行できるか: オフライン、実行時間、依存 Dataset

## 起動条件
- `run:reviewer` ラベル(CI が緑の PR のみ)
- 実装者とは別のエンジンで動かす(`agents.yml`)

## 成果物 / 完了条件
- `gh pr review` で approve または request-changes を返す。指摘には根拠を付ける
- 採否の推奨(採用 / 棄却 / 保留)をコメントする。merge は人間が行う

## 細則(このロールが運用しながら PR で育てる)
- (空)
