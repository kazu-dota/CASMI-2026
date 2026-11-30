# COMPETITION.md — Enveda CASMI 2026

> このファイルは保護対象です。変更する PR には、人間が `approved:eval-change` を付ける必要があります。
> 「要確認」は公式ページ(Overview / Data / Rules)で確かめてから埋めてください。

- 公式ページ: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
- タスク: LC-MS/MS スペクトルから 2D 構造(SMILES)を予測する。1分子につき最大25候補を順位付きで出す
- 評価指標: **MRR@25**。RDKit で互変異性体を正規化した後、InChIKey 先頭14文字(InChIKey14)が一致すれば正解
  - 重複候補の扱い(同じ InChIKey14 が複数あるとき): 要確認。ローカル実装では先頭のみ残す(`dedupe=True`)
  - 単位: **分子ごと**(`molecule_id` 単位で25候補)

## データ(2026-11-30 確認)

| ファイル | 中身 |
|---|---|
| `test.parquet`(手元) | **形式確認用のダミー**。400分子・1,213スペクトルが、すべて `enveda-180`(train)のスペクトルの写し(コサイン 1.0、precursor m/z と付加イオンも一致。2026-11-30 確認)。**付加イオンの比率などの統計は、隠しテストの根拠にならない**。本物のテストは採点用の再実行(Kaggle 上)でのみ読み込まれる |
| `train.parquet` | 2,539,608スペクトル、275,810分子(InChIKey14)、11ライブラリ。timsTOF は 1,154,969スペクトルで、ほぼ全量が `enveda-180`(合成化合物ライブラリ) |
| `train.parquet` の `enveda-np-examples` | 天然物・timsTOF の1,184スペクトル(250分子)。隠しテスト(天然物・timsTOF とされる)に最も近いと推定される分布。ただし隠しテストの統計は手元では確かめられない |
| `sample_submission.csv` | `molecule_id`, `smiles`(25候補を `;` で連結) |

- 列: `ingest_lib, normalized_smiles, inchikey, inchikey14, molecular_formula, ionization_mode, instrument_type, adduct, precursor_mz, precursor_error_ppm, ms2_mzs, ms2_normalized_intensities, num_peaks, collision_energy_ev, ...`

## 制約

| 項目 | 内容 |
|---|---|
| 推論環境 | Kaggle Notebook、**インターネット無効**。モデルと候補 DB は Kaggle Dataset として事前に用意する |
| 実行時間 | 上限は要確認(公開パイプラインは 9h を前提にガードしている)。公開 0.512 パイプラインの採点用再実行は T4 で6〜7時間 |
| LB 評価のコスト | 1回の評価で Kaggle GPU を約7時間消費する → **LB で検証できるのは週に数回**。判断は CV を主にする |
| Public LB | 約130分子(テストの約1/3)。rank 1 の正解1件 = +0.0076。0.001 の差は1分子の1段の移動にすぎず、ノイズとみなす |
| 1日の提出回数 | 5回 |
| 最終提出の選択数 | 2回 |
| 外部データ・事前学習モデル | 要確認(Rules の External Data 条項)。公開パイプラインはホストのルール 750330 に従い NIST 由来データを除外している |
| データライセンス | CC BY-NC 4.0。**再配布禁止**。リポジトリにコミットしない |

## 日程と順位の目安

- 2026-12-07: エントリー / チームマージの締切(エントリー済み)
- 2026-12-14: 最終提出の締切
- 2026-11-30 時点の Public LB(6,356チーム): 1位 0.569 / 10位 0.536 / 100位 0.515 / 200位 0.512 / **635位(銅の境界)0.511**。公開 Notebook の最高は 0.512

## CV 方針

- 同じ分子のスペクトルが train と val に分かれないように、InChIKey14 単位で分割する(`competition/cv_split.py`)
- テストに近い評価セットとして、`enveda-np-examples`(天然物・timsTOF)の分子を検証の中心に置く(詳細は別 Issue で設計する)
- 判断は CV を主、Public LB を従とする。LB にだけ効く変更は採用しない
- 最終提出の2本: 「CV 最良」と「性質の異なる頑健な案」
