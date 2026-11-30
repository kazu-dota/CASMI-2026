# experiments

実験ごとに `experiments/<exp-id>/` を作る。`exp-id` はブランチ名から `exp/` を除いたもの(例: `12-tautomer-rerank`)。

```
experiments/<exp-id>/
  README.md      # 仮説・再現手順(コマンド)
  config.yaml    # 設定
  metrics.json   # python -m harness.eval.run が生成(スキーマ: harness/tracking/metrics.schema.json)
  artifacts/     # 予測・重み・ログ(git 管理外)
```

- main に残るのは採用された実験だけ。棄却された実験は PR と `wiki/Experiment-Log.md` に残る
- Kaggle で LB スコアが出たら、`metrics.json` の `lb` に記入する
