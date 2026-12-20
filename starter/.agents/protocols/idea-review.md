# 仮説レビュー

実装や提出は行わず、対象 Issue に役割ごとに独立したコメントを残す。提案者本人はレビューしない。最初の行は次の形式とし、依頼された役割とラウンドを使う。

```
<!-- idea-review role=scientist round=1 verdict=go -->
<!-- idea-review role=data-scientist round=1 verdict=revise -->
<!-- idea-review role=author round=1 -->
```

- scientist は失敗の実在、因果の説明、既存案との違いを確認する。
- data-scientist は先のレビューを読み、反証用の対照、評価の独立性、検出できる差と累積予算を確認する。
- 各レビュアーは仮説の要約、最大の反論、最低限の検証、撤退条件を書き、go、revise、reject の一つを選ぶ。公開解法の再現・継ぎ足し、細かな調整だけの案は reject とする。
- 2人とも go なら優先順位の検討へ進める。両者 reject なら棄却。その他の場合は author が指摘ごとに応答し、本文を改訂して2回目のレビューへ進む。2回目も判定が割れたら保留する。ラベルは CI が集計する。
