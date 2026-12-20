# 別のコンペで使う実験ループ

[GitHub Releases](https://github.com/kazu-dota/CASMI-2026/releases) で対象の「実験ループ」を選び、**experiment-loop.zip** と **experiment-loop.zip.sha256** を取得します。GitHub が自動生成する Source code には大会固有のファイルも含まれます。配布先の閲覧権限はこのリポジトリと同じです。

Linux では両ファイルを同じ場所に置き、次のように検証できます。

```sh
sha256sum --check experiment-loop.zip.sha256
unzip experiment-loop.zip
cd experiment-loop
python -m harness.eval.run --pred examples/pred.csv --truth examples/truth.csv --exp-id demo
```

Windows では `Get-FileHash .\experiment-loop.zip -Algorithm SHA256` の結果を照合し、ZIP を展開します。新しいリポジトリには展開したフォルダの中身を隠しファイルごと登録します。セットアップ手順は ZIP 内の README.md にあります。

## 配布の流れ

- [ワークフロー](../.github/workflows/experiment-loop.yml) は main 向けの PR で ZIP の内容とチェックサムを検証します。別ディレクトリに展開し、サンプル評価、テスト、設定、シェルの実行権限を確認します。PR の確認用ファイルは Actions に7日間残ります。
- main へのマージが成立したときだけ、そのマージ先コミットから再構築・再検証して同じリポジトリの Releases に登録します。未マージのクローズ、main への直接 push、実験台帳の自動更新では配布しません。
- タグは `experiment-loop-<マージ先のコミットSHA>` です。同じ実行を再試行して配布済みの場合は、既存の2ファイルと照合し、相違があれば上書きせず失敗します。書き込み権限を使うのは配布ジョブだけです。社内外の fork からの PR 等でトークンが読み取り専用のときはリリースを作成できません。

## メンテナンス

[ビルドスクリプト](../scripts/build_starter.py) の SHARED は既存の共通コード、STARTER は [配布用のひな形](../starter/) から取り込むファイルを指定します。新規ファイルは自動で入りません。運用中のデータ、実験ログ、Notebook、ローカル設定、配布ワークフロー自体は対象外です。

```sh
uv run --locked python scripts/build_starter.py
uv run --locked pytest -q tests/test_starter_archive.py
```

出力先は dist/ です。ひな形は共通部品と合わせて初めて単独で動くため、動作確認には生成した ZIP を使います。
