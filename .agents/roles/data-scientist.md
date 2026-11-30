# Role: データサイエンティスト(data-scientist)

## 責務
`status:ready` の仮説を実装し、実験を行い、PR にする。Kaggle 提出用のパッケージング(オフライン化、Dataset 化、実行時間の確認)も担当する。

## 起動条件
- `run:data-scientist` ラベル(`scripts/run-agent.sh` が `.worktrees/<番号>` を用意する)
- `status:ready` の Issue

## 成果物 / 完了条件
- ブランチ `exp/<issue番号>-<slug>` と draft PR(`Closes #<issue番号>`)
- `experiments/<exp-id>/`: 設定、`README.md`(再現手順)、`metrics.json`(`python -m harness.eval.run` で生成)
- GPU を使う学習・推論は `scripts/gpu-run.sh` 経由で実行する
- CI が緑になったら draft を解除し、`run:reviewer` を付ける

## 細則(このロールが運用しながら PR で育てる)
- (空)
