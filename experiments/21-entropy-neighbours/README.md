# 21-entropy-neighbours — 手元ランカーの近傍をエントロピー類似度で選び、重み付けする

Issue #21(批判的レビュー: 科学者 go / DS go、条件付き)。**結論: 採用を推奨**(事前登録の基準を満たした)。**手元の基準ランカーの改善であり、Kaggle パイプラインへの直接の効果はない**(パイプラインはもともとエントロピー類似度を使っている)。

## 事前登録(DS の round 1)
- 主の腕: 近傍の**選び方も重みも**エントロピー(コサイン上位100 → 公開パイプラインのエントロピー類似度で並べ直して上位30 → 重みもエントロピー類似度)
- 採用基準: 主指標 cv の対応のある差が **+0.005 以上かつ 2σ 以上**。届かなければ「不明」で閉じ、val を見て再調整しない
- 副次ゲート: val_np/lib-absent が悪化しない。lib-present で1位を得た数・失った数も報告する

## 再現
```bash
uv run python -m competition.cv_suite --cv data/cv --exp-id 21-entropy-neighbours \
    --ranker competition.entropy_ranker:EntropyAnalogRanker
uv run python -m competition.analysis.paired_compare --cv data/cv \
    --a experiments/3-local-cv-baseline/artifacts --b experiments/21-entropy-neighbours/artifacts
```
(評価は CPU で約6分。比較の表は [paired_vs_baseline.md](paired_vs_baseline.md))

## 結果(基準: PR #16 の AnalogRanker)

| セット | シナリオ | 基準 | エントロピー | Δ [95%区間] | 1位を得た / 失った |
|---|---|---:|---:|---|---|
| val_np | lib-present | 0.9148 | 0.9160 | +0.0011 [−0.022, +0.025] | 10 / 8 |
| val_np | lib-absent | 0.5322 | 0.5399 | +0.0078 [−0.024, +0.041] | 15 / 17 |
| val_big | lib-present | 0.7039 | 0.7121 | +0.0082 [−0.000, +0.017] | 158 / 127 |
| val_big | lib-absent | 0.5781 | 0.5893 | +0.0112 [+0.002, +0.021] | 199 / 168 |
| **cv** | | **0.6410** | **0.6507** | **+0.0097 [+0.0013, +0.0181]**(σ 0.0043) | |

- 採用基準 +0.005 以上かつ 2σ(0.0086)以上 → **満たす**
- 副次ゲート: val_np/lib-absent は +0.0078(点推定で悪化なし、区間は広い)→ 通過

## 解釈
- PR #19 の観察(timsTOF → 他装置の同一分子検索で、エントロピーがコサインより hit@1 +5.2pt)は、類縁体の近傍(lib-absent)にもある程度移る(val_big lib-absent +0.011)
- 改善はほぼ一様に小さく、1位を得た数と失った数は拮抗している(val_big lib-absent で 199 / 168)
- 計算コスト: エントロピーの再計算で評価時間は約1.5倍

## 後続
- 採用されれば、以後の手元実験の比較基準をこのランカーに替える(`cv_suite` の既定は変えず、`--ranker` で明示する。基準を替えるかは人間が判断する)
- 科学者の条件のうち「ビンなしの許容誤差コサインとの比較」と「装置別の層別」は、主の腕の判定には不要だったため未実施(診断として残る)
