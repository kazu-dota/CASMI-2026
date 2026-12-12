# Role: データサイエンティスト(data-scientist)

## 責務
`status:ready` の仮説を実装し、実験を行い、PR にする。Kaggle 提出用のパッケージング(オフライン化、Dataset 化、実行時間の確認)も担当する。

## 起動条件
- `run:data-scientist` ラベル(`scripts/run-agent.sh` が `.worktrees/<番号>` を用意する)
- `status:ready` の Issue
- `run:idea-review`(アイデア Issue の批判的レビュー。`.agents/protocols/idea-review.md`。worktree は作らない)

## 成果物 / 完了条件
- ブランチ `exp/<issue番号>-<slug>` と draft PR(`Closes #<issue番号>`)
- `experiments/<exp-id>/`: 設定、`README.md`(再現手順)、`metrics.json`(`python -m harness.eval.run` で生成)
- GPU を使う学習・推論は `scripts/gpu-run.sh` 経由で実行する
- CI が緑になったら draft を解除し、`run:reviewer` を付ける
- アイデアの批判的レビュー: 科学者のコメントを読んだうえで、検出可能性・評価設計・リーク・rank 1 への影響・コスト(Kaggle 実行時間を含む)の観点でレビューコメントを書く。実装はしない
- 着手前に、公開コード・既存実験との差が評価の標準誤差に埋もれないかを確かめる。実質同じ、または改善が見込めないと分かったら、実装せず Issue に理由を書いて `result:rejected` で閉じる(原則 10)
- 実装に着手するときは、Issue 上のレビューで付いた条件(`go` の条件、撤退基準)を PR の「仮説」節に引き継ぐ

## 細則(このロールが運用しながら PR で育てる)
- (空)
