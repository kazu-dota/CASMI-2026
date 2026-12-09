# 78-ab-diagnosis — f531 の25位圏外の正解は、探索幅(A)と生成(B)のどちらで拾えるか

Issue #78。2本目の提出の候補として「上位2件を固定し、f531 の25位圏外の正解を拾う」案を、f531 を正解つきの分子で走らせて測った。

## 判断の基準(実行前に人間と合意)
- この検証集合で +0.019(0.531 → 0.550 相当)を出すには、全件を3位に上げ、ほかの正解を一切押し下げないとしても、最低 `0.019 × N × 3` 分子を新たに拾う必要がある(N = 186 なら 11 分子)
- f531 が低確信(`_weak_group`)で正解を25位以内に出せず、延長した26〜200位に正解が残っていた分子がこの数に届かなければ、案の優先度を下げる

## 方法
- **検証分子:** 外部ライブラリ(`taeyangg4/casmi26-extlib-gnps-full`)の天然物で、train になく、天然物の知識表に載り、[M+H]+ / [M-H]- のもの。前駆体 m/z が構造の理論値から 5 ppm 以上ずれるスペクトルは除いた(前駆体 0、付加イオンの不一致、0.1 単位の丸めがあり、エンジン2が飛ばして停止したため)。**186 分子、258 スペクトル**
- **f531 の実行:** `competition/kaggle/f531_cv/`。公開 0.531 Notebook の埋め込みソース(b85+lzma、base64、base64+zlib を任意の深さ)の `/kaggle/input` をミラーへ書き換え、SHA-256 の照合値を更新した(元と同じ 27 か所が一致)。テストを検証分子に差し替え、同じ分子の参照スペクトルを外部ライブラリから隠した(MassBank 2,283 行、外部 GNPS 312 行)。衝突エネルギーは一律 40 eV、`instrument_type` は timsTOF
- **延長リスト:** 最終25件の後ろに、f531 の内部の候補リスト(融合のあふれ 15・エンジン2 40・主エンジンの続き 60・PubChem 経路 25・VT 50)を順位の round-robin でつないだ(1 分子あたり約140件)
- **区分:** A1 = 延長リストの 26〜200 位に正解、A2 = プールにはあるが内部リストにない、M = 質量の窓(−3.0〜+4.6 ppm)の外、B = プールにない
- **生成の到達(B):** #49 の 47 変換と #61 の MMP 規則を、プールのすべての構造を親として当てた上限(`generation_reach.py`、`mmp_reach.py`)

## 結果

### f531(この検証集合、`metrics.json`)
| | MRR@25 | 1位 | 25位以内 |
|---|---:|---:|---:|
| f531 の最終リスト | 0.655 | 52.2% | 93.5% |

### 圏外 12 分子の内訳
| 区分 | 低確信(54 分子) | それ以外(132 分子) | 計 |
|---|---:|---:|---:|
| A1: 26〜200 位に正解あり | **3**(45・59・140 位) | 6 | 9 |
| A2 | 0 | 1 | 1 |
| B | 0 | 2 | 2 |
| M | 0 | 0 | 0 |

A1 の正解は、主エンジンの続きに 6、融合のあふれに 3。延長リストでの順位の四分位は 45 / 86 / 90。

### B: 生成規則での到達(構造だけの上限)
| 集合 | B | #49 の変換 | MMP 規則 | どちらか |
|---|---:|---:|---:|---:|
| 外部の天然物(前処理前の 203 分子) | 9 | 4 | 2 | 5 |
| val_np(train を抜いた場合) | 17 | 15 | 10 | 15 |

外部の天然物で、#49 に MMP を加えて初めて届くのは1分子。1〜2位を固定してそれを3位に入れても、全体の MRR は最大で約 +0.0016。

### 記録のある化合物は候補源に残る
train を抜いても、正解構造が COCONUT 由来でプールに残る割合は、val_np で 83〜96%、外部の天然物で 96%。

## 結論
**棄却(優先度を下げる)。**
- A: 低確信・圏外・26〜200 位に正解ありは 3 / 186 で、基準(11)に届かない。低確信の条件を外しても 9
- B: 生成規則で新たに届くのは 203 分子中最大 5(MMP で初めて届くのは 1)

## 限界
- この集合では f531 の25位以内が 93.5% で、隠しテストで推定した 56〜76%(公開 0.509 版の打ち切り LB から)より高い。記録のある化合物が中心で、隠しテストの取りこぼしの典型を十分に含んでいない可能性がある。件数を隠しテストの割合に読み替えない
- 圏外 12 分子のうち 10 は、合成化合物の MULTIPLEX ライブラリ由来
- 装置は主に Orbitrap(本番は timsTOF)。参照の隠しは完全でなく、ライブラリ一致 ≥ 0.825 が 6.5% 残った
- GPU の消費は計約 12 時間(試運転 1、失敗 2.5、本番 8.4)

## 再現
```bash
kaggle kernels pull easonyanyan/casmi26-v75-san531 -p <work>/base -m
uv run python -m competition.kaggle.f531_cv.make_notebook --src <work>/base --out <work>/out
PYTHONUTF8=1 kaggle kernels push -p <work>/out          # T4、約 8.4 時間
PYTHONUTF8=1 kaggle kernels output kazu02/casmi26-f531-cv -p <work>/res --file-pattern cv_out
uv run python -m competition.analysis.f531_cv_diagnosis --cv-out <work>/res/cv_out \
    --pool data/ext/pool_meta.parquet --np-table data/ext/natural_products.parquet --exp-id 78-ab-diagnosis
# B の到達(siteloc.py / mmp_rules.py は #49 / #61 のブランチから取る)
uv run python -m competition.analysis.generation_reach --siteloc <dir>/siteloc.py \
    --pool data/ext/pool_meta.parquet --answers <csv> --out <csv>
uv run python -m competition.analysis.mmp_reach --mmp-rules <dir>/mmp_rules.py \
    --meta data/cv/meta.parquet --pool data/ext/pool_meta.parquet --answers <csv> --out-dir <dir>
```
