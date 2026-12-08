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

### 2. テストは val_np ではなく enveda-180 に似ている(正解を使わない比較、`test_resemblance`)

| 集合 | 分子数 | 質量 p10 / p50 / p90 | 知識表 10 ppm: 0 件 | 同: 中央値 | enveda-180 の式と一致: 2 ppm | 同: 5 ppm |
|---|---:|---|---:|---:|---:|---:|
| test | 400 | 279 / 328 / 374 | 0.24 | 2 | 0.67 | 1.00 |
| val_np | 250 | 208 / 354 / 611 | 0.04 | 17 | 0.25 | 0.41 |
| enveda-180(抜いた分子) | 2945 | 281 / 329 / 374 | 0.21 | 3 | 0.69 | 0.99 |
| 知識表の天然物(質量をテストに合わせた) | 3000 | 278 / 329 / 372 | 0.00 | 53 | 0.39 | 0.67 |

- 質量の分布、近くにある記録のある天然物の数、enveda-180 の分子式との一致率の3つとも、テストは enveda-180 とほぼ同じで、val_np とも記録のある天然物とも違う
- 記録のある天然物の質量の範囲をテストに合わせても(最下行)、10 ppm 以内に知識表の構造がない分子は 0%。テストでは 24% にない。テストの少なくとも約4分の1は知識表に載っていない
- `COMPETITION.md` の「`enveda-np-examples` がテストに最も近い分布」は、この3つの指標では支持されない(保護対象のため、この PR では変えない)

## Public の結果: 0.165(2026-12-08 提出、submission 59546502)

| テストが似ているのは | 予想 | 実際 |
|---|---:|---:|
| val_np(登録数の多い標準品) | 約 0.70 | |
| enveda-180 | 約 0.00 | |
| | | **0.165**(Public 約130分子、95% 区間はおよそ ±0.06) |

- 提出前の予想(0.10 以下、テストは enveda-180 型)は外れた。「テスト = enveda-180 の化学空間」は言い過ぎだった
- enveda-180 の分子ではプローブは1件も25位以内に入らない(1,000 分子で 0.000)。したがって 0.165 は、テストのうち**記録のある天然物**から来ている。テストは「大半が enveda-180 型 + 一部が記録のある天然物」の混合とみる
- 記録のある天然物の部分が val_np 並み(MRR 0.695)なら、Public の約4分の1(約30分子)。登録数がもっと低い天然物なら、割合はもっと大きい。質量・分子式の比較(上の表)が enveda-180 に近いことと合わせると、多くても半分には届かないとみる

## 結論

**棄却(仮説の全体について)。** テスト全体は val_np 型ではない(0.165 ≪ 0.695)。ただし、登録数が効く記録のある天然物の部分集合はある。

次に測ること:
1. **土台への上乗せ:** テストの各分子で、プローブの1位と f531 の1位が一致する割合を見る(正解不要)。f531 がすでにその天然物を1位にしていれば、上乗せはない
2. **分子ごとの振り分け(候補探索):** 「記録のある天然物か、enveda-180 型か」を分子ごとに見分け、候補の層を変える。手がかりは、窓の中の登録数の多い天然物の有無、enveda-180 の分子式との一致、enveda-180 の train のスペクトルとの類似度
3. **評価:** val_np だけでも enveda-180 だけでもテストを代表しない。両者を混ぜた集合(目安 3:1)で判断する

## 再現

```bash
# プローブを val_np と enveda-180 の抜き出しで採点し、metrics.json を書く(CPU、約3分)
uv run python -m competition.analysis.pop_probe_eval --cv data/cv \
    --np-table data/ext/natural_products.parquet --exp-id 76-pop-probe
# 正解の性質を変えた目安
uv run python -m competition.analysis.pop_probe_calibration --np-table data/ext/natural_products.parquet
# テストと各集合の比較(正解を使わない)
uv run python -m competition.analysis.test_resemblance --data data \
    --np-table data/ext/natural_products.parquet
# Kaggle の script kernel を作る(提出は人間の承認後)
uv run python -m competition.kaggle.pop_probe.build --out <dir> && kaggle kernels push -p <dir>
```

`data/ext/natural_products.parquet` は Kaggle Dataset `dmitriigluzdov/casmi26-natural-product-knowledge-table` の同名ファイル(9,575,768 バイト、同じ大きさを確認)。来歴(#14)は「高」だが、理由は `external_reference_spectra/` の生成スクリプトがないことで、このプローブが読む本体の表は `build_np.py` で作り直せる。
