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
| グループのキー | 指標と同じ、互変異性体を正規化した InChIKey14(`mkey`)。train の1.6%の構造で元のキーと異なる |
| val_np | enveda-np-examples の250分子(天然物・timsTOF、1,184スペクトル)。隠しテストに最も近いと推定 |
| val_big | fold 0 の3,000分子(enveda-180 以外のライブラリ)。[M+H]+ / [M-H]- を各1本(3,693スペクトル)。precursor と分子式が 10 ppm 以上ずれるスペクトルは使わない |
| lib-present | クエリと同じライブラリにある正解分子(mkey 単位)のスペクトルだけを参照から隠す |
| lib-absent | 正解分子(mkey 単位、互変異性体の別名を含む)のスペクトルを参照からすべて隠す。構造は候補プールに残る |
| 候補プール | train + 公開パイプラインのプール + 天然物の表 = **734,540構造**。質量は分子式から再計算。出所の列は持たない |
| 主指標 `cv` | val_big の2シナリオの MRR@25 の平均。**副次ゲート**: val_np/lib-absent がノイズ以上に下がる変更は採用しない |

ランカーの契約(`competition/cv_suite.py` の docstring):
1. `policy.rows_to_mask` の行を、そのシナリオの参照から隠す
2. 候補は pool.parquet から取る(生成した候補を足すのはよい)
3. **構造の出所(train や meta に載っているか、どの DB か)を信号にしない**
4. 学習するものは `heldout_keys(cv_dir)` の分子を学習から除く

## 結果

| セット | lib-present | lib-absent |
|---|---:|---:|
| val_np | 0.9148 | 0.5322 |
| val_big | 0.7039 | 0.5781 |
| **cv** | | **0.6410** |

リークのプローブ(`competition/probes.py:TrainPriorRanker`。スペクトルを使わず「train の構造を先に、次に ppm 順」で並べる契約違反のランカー): val_np 0.4005、val_big 0.4408(両シナリオ同値)。**出所の事前分布だけで、この程度の MRR が出る。** 契約3はこれを防ぐためのもの。

修正の前後(レビュー指摘1・2・6への対応): val_np lib-absent 0.5467 → 0.5322(互変異性体の別名が隠れるようになった)、val_big 0.6706 / 0.5684 → 0.7039 / 0.5781(質量の誤注記を外し、抽出した分子が変わった)。
候補プールを train のみ(27.6万構造)にした最初の版では、窓に入る候補数の中央値が13〜18件しかなく易しすぎた。今の中央値は50〜60件。

## 解釈と限界

- **正解は必ず候補プールに入っている。** 本番では「正解が候補に入らない」ことが主な失点なので、この CV は recall 改善(#8 など)の効果を測れない。recall を扱うときは、正解をプールから外すシナリオを追加する必要がある
- lib-present の val_np(0.91)は、本番の rank 1 正解率(約47%)よりはるかに高い。テスト分子の多くは、ライブラリにスペクトルがない(lib-absent に近い)か、プールにない可能性が高い
- 3,000分子の水準の標準誤差は約0.008。ただし同じ分子集合で比べる差分の誤差はずっと小さいので、改善の比較は対応のある差で判断する
