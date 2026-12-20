# Kaggle 実験ループ

自前の比較基準を作り、失敗の原因を検証して、続けるか撤退するかを記録するためのひな形です。公開資料からは原理だけを借り、実装は独自に設計します。特定コンペの解法、学習済み重み、データは含みません。

## 最初の動作確認

ZIP を展開し、`experiment-loop` ディレクトリで次を実行します。Python 3.11 以上なら最初のコマンドだけで評価を試せます。

```sh
python -m harness.eval.run --pred examples/pred.csv --truth examples/truth.csv --exp-id demo
uv sync
uv run pytest -q
```

架空の4件の分類例で正解は3件です。`experiments/demo/metrics.json` の `cv` が 0.75 になります。Git 初期化前の `git_sha` は unknown になることがあります。デモ出力は Git の対象外です。

## 新しいコンペを始める

1. [COMPETITION.md](COMPETITION.md) に課題、使用条件、分割、評価基準を記入します。学習用・探索用・最終確認用の重複を点検します。
2. [評価例](competition/eval_impl.py) の METRIC を競技用に置き換え、[設定](pyproject.toml) の primary_metric と higher_is_better を合わせます。予測は id,rank,candidate、正解は id,answer の CSV です。別形式には変換処理を用意します。例題と tests/test_starter.py の期待値も更新してください。
3. 空のリポジトリで main を作り、展開した中身を隠しファイルごと登録します。GitHub の Actions で labels を実行し、組織ならリポジトリ変数 APPROVERS に承認者の GitHub ログイン名をカンマ区切りで指定します。最初の uv sync で作る uv.lock も保存します。
4. [運用原則](AGENTS.md) に従って実験 Issue を起票し、[レビュー](.agents/protocols/idea-review.md) を経て、人間が着手を承認します。PR の判定ラベルと [実験台帳](wiki/Experiment-Log.md) で結果を追います。台帳の自動追記には Actions から main への書き込みが必要です。

## エージェントの利用は任意

Linux または WSL で Git、GitHub CLI、uv、[担当ごとの CLI](agents.yml) を用意します。ZIP 展開時に権限が消えた場合は `chmod +x scripts/*.sh` を実行します。ローカルで承認者一覧を指定する場合は環境変数 APPROVERS を設定します。

```sh
scripts/idea-review.sh 12
scripts/run-agent.sh data-scientist 12
```

12 は実際の Issue 番号に置き換えます。2行目は計画・両者のレビュー・承認者・ready を確認してから作業環境を作ります。実装の独自性、記入内容の妥当性、計画変更後の再審査は人が確認します。この検査は起動スクリプトの入口に限られます。直接の CLI 操作を制限するものではありません。

自動起動は初期状態で無効です。利用する場合のみ、信頼できる非公開リポジトリで専用の self-hosted Linux runner、agent ラベル、AGENT_REPO_DIR、必要な認証と APPROVERS を用意し、AGENT_DISPATCH を true にします。GPU キューには task-spooler が必要です。Kaggle への自動提出は行いません。
