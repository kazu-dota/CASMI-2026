# CASMI 2026 実習ノート

薬剤師国家試験で触れた有機化学と機器分析を、カフェインのスペクトル1本から復習します。6回の実習を終えると、候補を探し、順位を評価し、外れ方から次に試す仮説を1つ書けます。所要時間の目安は全体で約4時間です。 [学習ロードマップ](../casmi-learning-roadmap.md)

## 始め方

リポジトリのルートで次を実行し、JupyterLab のファイル一覧から第1回を開きます。Python 3 カーネルを選び、上から順にセルを実行します（Windows・Linux は `Shift+Enter`）。演習は結果を予想してから値を変え、「解答例」で確認してください。

```bash
uv run --locked --with jupyterlab --with matplotlib jupyter lab wiki/Science/casmi-course/01-ion-mass.ipynb
```

初回は JupyterLab と描画ライブラリの取得にネット接続が必要です。教材のセルは同じフォルダの `practice_data.py` を読み込み、ローカルの CPU で動きます。実習中に競技データのダウンロードや Kaggle への提出は発生しません。 [JupyterLab の起動手順](https://jupyterlab.readthedocs.io/en/stable/getting_started/starting.html)

## 学ぶ順序

第1〜3回は、カフェインの測定値から中性質量とピークを取り出し、候補を検索します。第4回でカフェインを分子 A と呼び、練習用の分子を足して採点します。第5回で A〜E を検証側に置き、同じ構造が学習側に残っていないか確認します。第6回では、その A〜E の順位を使って次に試す変更を選びます。

| 回 | 実習 | 次に使う結果 |
|---|---|---|
| 1 | [付加イオンから中性分子の質量を求める](01-ion-mass.ipynb) | 補正した中性質量 194.08002 Da |
| 2 | [カフェインのスペクトルを読む](02-read-spectra.ipynb) | 40 V の参照ピークと測定条件 |
| 3 | [構造候補を集めて順位を付ける](03-rank-candidates.ipynb) | 既定の条件でカフェインが1位 |
| 4 | [正解の順位を評価する](04-evaluate-ranks.ipynb) | 分子ごとの順位を MRR@25 と Hit@25 に集計する方法 |
| 5 | [分子単位でデータを分ける](05-prevent-leakage.ipynb) | 学習側から同一構造を外した A〜E の検証集合 |
| 6 | [外れ方から次の実験を選ぶ](06-analyze-errors.ipynb) | 次に試す仮説と比較条件 |

第1〜3回では出典を記載した MassBank のカフェインの数値を一部使います。架空の候補、順位、分割用のデータは各回で「練習用」と明記しています。掲載の計算結果は手順を学ぶための例です。
