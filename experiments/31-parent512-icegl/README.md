# 31-parent512-icegl

仮説・根拠は Issue #31。提出するノートブックは `competition/kaggle/exp365-icegl/`。

## ファイル
- `isomer_signal.json`: 同じ分子式の候補の中で、各信号(NLC / ICEBERG / GLACIER / ICE+GL)が正解を上に置くかを測った結果
  - `kazu02/casmi26-isomer-signal` v8 の出力。コードは `competition/kaggle/isomer_signal/`
  - 入力は val_np の pipeline-CV 実行(#29)
- `metrics.json`: harness の出力。ただし変更前の 0.512 パイプラインを val_np で測った値で、汚染されている(#29)。この変更の根拠にはしない

## 再現
```bash
python competition/kaggle/isomer_signal/build.py --out /tmp/isosig && scripts/kaggle-push.sh /tmp/isosig
```

## 汚染を避けた測り方
パイプラインの候補の並びは、val_np で学習したスコアラーの影響を受けている。そこで次の手順で測った。
1. 25候補のうち、同じ分子式の候補の並びを無作為に入れ替える
2. 各信号の値だけで、そのグループを並べ直す
3. 正解の順位を見る

測ったのは次の2つ。
- 正解と、同じ分子式の誤り候補との勝率
- 正解がグループの1位に来た分子の数(無作為なら Σ1/|G|)

20回入れ替えたときの MRR の差も `*_shuffled_dmrr` に記録した。入れ替えた並びが土台なので、改善の絶対値は実際の効果ではない。
