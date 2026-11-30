# 3-local-cv-baseline — 手元 CV の確立と最初の手元ベースライン

Issue #3。評価の土台(`competition/cv_data.py`, `competition/cv_suite.py`)と、比較の基準になる手元ベースライン(`competition/local_baseline.py:AnalogRanker`)。

## 再現

```bash
# 1) 依存データ(data/ext/): 公開パイプラインの候補プールと天然物の表(いずれも Kaggle 公開 Dataset の1ファイル)
kaggle datasets download dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets -f casmi26-v2-pool/pool_meta.parquet -p data/ext
kaggle datasets download dmitriigluzdov/casmi26-natural-product-knowledge-table -f natural_products.parquet -p data/ext
# 2) 索引・候補プール・評価セット(初回のみ。約5分。data/cv/ に約0.7GB)
uv run python -m competition.cv_data --data data --out data/cv
# 3) 評価(約5分、CPU)
uv run python -m competition.cv_suite --cv data/cv --exp-id 3-local-cv-baseline
```

## 評価の設計

| 項目 | 内容 |
|---|---|
| val_np | enveda-np-examples の250分子(天然物・timsTOF、1,184スペクトル)。テストに最も近い |
| val_big | fold 0 の3,000分子(enveda-180 以外のライブラリ)。[M+H]+ / [M-H]- を各1本(3,687スペクトル) |
| lib-present | クエリと同じライブラリにある正解分子のスペクトルだけを参照から隠す |
| lib-absent | 正解分子のスペクトルを参照からすべて隠す(構造は候補プールに残る) |
| 候補プール | train 27.6万 + 公開パイプラインのプール + 天然物の表 = **73.5万構造**。正解は必ずプールに含まれる |
| 主指標 `cv` | val_big の2シナリオの MRR@25 の平均 |

## 結果

| セット | lib-present | lib-absent |
|---|---:|---:|
| val_np | 0.9148 | 0.5467 |
| val_big | 0.6706 | 0.5684 |
| **cv** | | **0.6195** |

候補プールを train のみ(27.6万構造)にした場合は、val_big が 0.7113 / 0.6310、val_np が 0.9303 / 0.6384 だった。窓に入る候補数の中央値が13〜18件しかなく易しすぎたため、プールを広げた。広げた後の中央値は50〜60件。

## 解釈と限界

- **正解は必ず候補プールに入っている。** 本番では「正解が候補に入らない」ことが主な失点なので、この CV は recall 改善(#8 など)の効果を測れない。recall を扱うときは、正解をプールから外すシナリオを追加する必要がある
- lib-present の val_np(0.91)は、本番の rank 1 正解率(約47%)よりはるかに高い。テスト分子の多くは、ライブラリにスペクトルがない(lib-absent に近い)か、プールにない可能性が高い
- 3,000分子の水準の標準誤差は約0.008。ただし同じ分子集合で比べる差分の誤差はずっと小さいので、改善の比較は対応のある差で判断する
