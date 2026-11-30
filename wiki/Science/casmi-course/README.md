# CASMI 2026 実習ノート

薬剤師国家試験で触れた有機化学と機器分析を、カフェインのスペクトル1本から復習します。6回の実習を終えると、候補を探し、順位を評価し、外れ方から次に試す仮説を1つ書けます。所要時間の目安は全体で約4時間です。 [学習ロードマップ](../casmi-learning-roadmap.md)

## 始め方

リポジトリのルートで次を実行し、JupyterLab のファイル一覧から第1回を開きます。Python 3 カーネルを選び、上から順にセルを実行します（Windows・Linux は `Shift+Enter`）。演習は結果を予想してから値を変え、「解答例」で確認してください。

```bash
uv run --locked --with jupyterlab --with matplotlib jupyter lab wiki/Science/casmi-course/01-ion-mass.ipynb
```

初回は JupyterLab と描画ライブラリの取得にネット接続が必要です。教材のセルは同じフォルダの `practice_data.py` を読み込み、ローカルの CPU で動きます。実習中に競技データのダウンロードや Kaggle への提出は発生しません。 [JupyterLab の起動手順](https://jupyterlab.readthedocs.io/en/stable/getting_started/starting.html)

## 学ぶ順序

| 回 | 実習 | 手元に残すもの |
|---|---|---|
| 1 | [付加イオンから中性分子の質量を求める](01-ion-mass.ipynb) | イオンの種類と質量補正のメモ |
| 2 | [カフェインのスペクトルを読む](02-read-spectra.ipynb) | 条件ごとのピーク比較 |
| 3 | [構造候補を集めて順位を付ける](03-rank-candidates.ipynb) | 許容差を変えた候補順位 |
| 4 | [正解の順位を評価する](04-evaluate-ranks.ipynb) | MRR@25 と Hit@25 の読み分け |
| 5 | [分子単位でデータを分ける](05-prevent-leakage.ipynb) | 検証分子が参照先に残っていないかの確認方法 |
| 6 | [外れ方から次の実験を選ぶ](06-analyze-errors.ipynb) | 仮説・比較条件・判定基準をまとめた実験案 |

第1〜3回では出典を記載した MassBank のカフェインの数値を一部使います。架空の候補、順位、分割用のデータは各回で「練習用」と明記しています。掲載の計算結果は手順を学ぶための例です。
