# COMPETITION.md — Enveda CASMI 2026

> このファイルは保護対象です。変更する PR には、人間が `approved:eval-change` を付ける必要があります。
> 「要確認」は公式ページ(Overview / Data / Rules)で確かめてから埋めてください。

- 公式ページ: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
- タスク: LC-MS/MS スペクトルから 2D 構造(SMILES)を予測する。1分子につき最大25候補を順位付きで出す
- 評価指標: **MRR@25**。RDKit で互変異性体を正規化した後、InChIKey 先頭14文字(InChIKey14)が一致すれば正解
  - 重複候補の扱い(同じ InChIKey14 が複数あるとき): 要確認。ローカル実装では先頭のみ残す(`dedupe=True`)
  - 単位(分子ごと / スペクトルごと): 要確認
- テストデータ: 約400分子、timsTOF で取得(学習データの公開ライブラリとは装置が異なり、分布がずれる可能性がある)

## 制約

| 項目 | 内容 |
|---|---|
| 推論環境 | Kaggle Notebook、**インターネット無効**。モデルと候補 DB は Kaggle Dataset として事前に用意する |
| 実行時間の上限 | 要確認 |
| 1日の提出回数 | 要確認 |
| 最終提出の選択数 | 要確認(通常2本) |
| 外部データ・事前学習モデル | 要確認(Rules の External Data 条項) |
| データライセンス | CC BY-NC 4.0。**再配布禁止**。リポジトリにコミットしない |

## 日程

- 2026-12-07: エントリー / チームマージの締切(エントリー済み)
- 2026-12-14: 最終提出の締切

## CV 方針

- 同じ分子のスペクトルが train と val に分かれないように、InChIKey14 単位で分割する(`competition/cv_split.py`)
- 判断は CV を主、Public LB を従とする。LB にだけ効く変更は採用しない
- 最終提出の2本: 「CV 最良」と「性質の異なる頑健な案」
