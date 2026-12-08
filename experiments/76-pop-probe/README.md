# 76-pop-probe — テストの正解は登録数の多い天然物に偏っているか

Issue #76。スペクトルを一切読まず、観測した中性質量 ±10 ppm にある天然物の知識表(LOTUS + NPAtlas)の構造を、PubChem の登録物質数の順に並べるだけのプローブ。val_np の正解が「有名な市販の標準品」に偏っていることから、テストも同じかを Public 1回で確かめる目的で作った。

## 結果

### 1. プローブの手元の値(`metrics.json`)

| 集合 | MRR@25 | 1位 | 25位以内 |
|---|---:|---:|---:|
| val_np(250 分子) | **0.695** | 61.2% | 82.0% |
| enveda-180 から無作為に抜いた分子(1,000) | **0.000** | 0% | 0% |

同じ手順で、正解の性質を変えた目安(`pop_probe_calibration`、知識表の InChIKey14 で一致を判定):

| 正解の集合(train 外、質量 150〜1200) | MRR |
|---|---:|
| 知識表から無作為 | 0.243 |
| 登録数 ≥ 10 | 0.310 |
| 登録数 ≥ 100 | 0.557 |

### 2. 訂正: 配布された test.parquet は enveda-180 の訓練行の写し

最初の版では、配布された `test.parquet` の質量分布などが enveda-180 とほぼ同じことから「テストは enveda-180 に似ている」と書いた。これは誤りだった。

- 配布ファイルの全 1,213 スペクトルは、enveda-180 の訓練行と完全に一致する(前駆体 m/z・付加イオン・基準ピーク強度・ピーク列で照合、1,213 / 1,213)。400 分子はそれぞれ訓練の InChIKey14 にちょうど1つずつ対応する。Kaggle の Discussion でも同じ照合が報告されている
- 提出時には隠しテストに差し替わり、Public LB もその一部で採点される。配布ファイルからは、本番のテストの性質は何も分からない
- そのため、比較のスクリプト(`test_resemblance.py`)は PR から外した

## Public の結果: 0.165(2026-12-08 提出、submission 59546502)

プローブは提出時に隠しテストで再実行されるので、この値は本番のテストについての情報になる。

| 正解の集合 | プローブの MRR |
|---|---:|
| val_np(意図的に選ばれた有名な天然物 250 種) | 0.695 |
| 知識表の天然物(train 外から無作為、手元の目安) | 0.243 |
| **隠しテストの Public 部分** | **0.165**(約130分子、95% 区間はおよそ ±0.06) |
| enveda-180 の分子 | 0.000 |

- 隠しテストの正解は、val_np よりはるかに「有名でない」。知識表から無作為に選んだ天然物の目安(0.243)より低いので、知識表に載っていない正解か、登録数の少ない正解がかなり混ざっているとみる
- val_np で「有名な化合物を上に置く変更」を測ると、効果は高く出る。val_np の平均点だけで採否や最終提出を決めるのは危ない

## 結論

**棄却。** 隠しテストの正解は、val_np のような登録数の多い標準品には偏っていない(0.165 ≪ 0.695)。登録数を今より強く使う方向は取らない。

この結果の使い道: val_np で測った改善は、正解の有名さ(登録数の階層)ごとに分けて報告する。有名な正解だけで稼いだ改善は、本番では割り引いて読む。

## 再現

```bash
# プローブを val_np と enveda-180 の抜き出しで採点し、metrics.json を書く(CPU、約3分)
uv run python -m competition.analysis.pop_probe_eval --cv data/cv \
    --np-table data/ext/natural_products.parquet --exp-id 76-pop-probe
# 正解の性質を変えた目安
uv run python -m competition.analysis.pop_probe_calibration --np-table data/ext/natural_products.parquet
# Kaggle の script kernel を作る(提出は人間が行う)
uv run python -m competition.kaggle.pop_probe.build --out <dir> && kaggle kernels push -p <dir>
```

`data/ext/natural_products.parquet` は Kaggle Dataset `dmitriigluzdov/casmi26-natural-product-knowledge-table` の同名ファイル(9,575,768 バイト、同じ大きさを確認)。来歴(#14)は「高」だが、理由は `external_reference_spectra/` の生成スクリプトがないことで、このプローブが読む本体の表は `build_np.py` で作り直せる。
