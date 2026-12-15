# 公開用パッケージの作り方

公開対象は [showcase](../showcase/README.md) 以下です。このディレクトリだけで説明、スライド、集計結果、動作例を読めます。

開発リポジトリの履歴にはローカルのパス、コミット作成者のメールアドレス、分子単位の表が残っています。開発環境には外部の Notebook や自動実行用の設定もあります。元リポジトリの公開範囲を保ち、確認したファイルだけを新しい公開先に置く想定です。

## 書き出し

変更をコミットした状態でリポジトリのルートから実行します。作業中の未追跡ファイルは含まれません。

```sh
python -m unittest discover -s showcase
python -c "from pathlib import Path; Path('dist').mkdir(exist_ok=True)"
git archive --format=zip --prefix=CASMI-2026/ --output=dist/CASMI-2026-public.zip HEAD:showcase
python -m zipfile -l dist/CASMI-2026-public.zip
```

## 公開前の確認

- ZIP の中身は README、振り返り、HTML、Python 4本、評価用 JSON 9件です。JSON は各実験ブランチの `experiments/<id>/metrics.json` をそのまま転記しました。番号は実験当時の Issue 番号です。
- ZIP を空のディレクトリに展開し、`CASMI-2026` 内で `python demo.py` と `python -m unittest` を実行します。ブラウザで `talk.html` を開き、最終順位と出典を確認します。
- 競技データや第三者の Notebook の追加、元の Git 履歴や Issue、Actions の移行は行いません。新規リポジトリのルートには展開した `CASMI-2026` の中身を置きます。再配布用ライセンスは未設定です。
