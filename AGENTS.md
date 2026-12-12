# AGENTS.md — 共通原則(Claude / Codex 共通の正本)

このリポジトリは Kaggle コンペをエージェントのループで進めるための基盤です。
ここには **全ロール共通の最小原則** だけを置きます。細則は各ロールのファイル(`.agents/roles/<role>.md`)にあり、ロール自身が PR で育てます。
会話・説明・Issue / PR の本文は日本語で書いてください。コード内の識別子は英語です。

## 共通原則

1. **状態は GitHub に置く。** 決定・結果・学びは Issue / PR / Project / `wiki/` に残し、会話にだけ残さない。
2. **1 Issue = 1 仮説、1 PR = 1 実験。** 棄却した結果も `result:*` ラベルを付けて close する(実験ログは CI が `wiki/Experiment-Log.md` に自動で記録する)。
3. **スコアは評価ハーネスの出力だけ。** 主張する数値には `experiments/<id>/metrics.json`(`python -m harness.eval.run` が生成)を伴わせる。
4. **評価の土台は人間の承認なしに変えない。** 対象は `pyproject.toml` の `[tool.harness].protected_paths`(評価ハーネス・CV 分割・`COMPETITION.md`)。
5. **コミットしないもの:** 競技データ(CC BY-NC)、モデルの重み、秘密情報。成果物は `experiments/<id>/artifacts/`(git 管理外)に置く。
6. **GPU を使う処理はキュー経由で実行する**(`scripts/gpu-run.sh`)。
7. **`approved:*` ラベルの付与、PR の merge、Kaggle への提出は人間が行う。** エージェントは行わない。
8. **CI が赤い PR はレビューに回さない。** CI を通すのは作業者の責任とする。
9. **人間の承認が必要な場合は Slack で依頼する。** 指定のチャンネルに投稿し、指定がなければ承認者に DM を送る。依頼には承認してほしい操作、理由、関連する Issue / PR のリンク（ある場合）を添える。
   - 宛先が不明な場合は会話で確認する。Slack に接続できない場合は会話で状況を伝える。承認が必要な操作は承認を得るまで保留する。
   - プロジェクト上の承認結果は関連する Issue / PR に残す。実行ツールに専用の承認画面がある場合は、その画面での承認も受ける。
10. **公開コード・既存実験と実質同じことはしない。** 起票・着手の前に、公開コードの再現、パラメータや閾値の微調整だけの変更、改善が見込めない案でないかを確かめる。次のいずれかに当たれば起票も着手もしない(比較の対照に使うベースラインの再現は1回だけ可)。
    - 公開コード・既存実験(close 済みを含む)との出力差が、評価の標準誤差に埋もれる見込み
    - 失点のどの段階(探索・生成・ランキング)をなぜ改善できるのかを、根拠付きで答えられない
    - 棄却済みの案と同じで、前回との違いを説明できない

機械的に検査できるルールは CI(`.github/workflows/`)が強制します。CI が見ているものを、エージェントが別途ルールとして覚える必要はありません。

## 地図

| 何を | どこに |
|---|---|
| 設計の全体像・状態遷移 | `docs/design.md` |
| コンペ固有の事実(指標・制約・締切・ライセンス) | `COMPETITION.md` |
| ロール定義(正本) | `.agents/roles/*.md` |
| ロール横断の手順(批判的レビューなど) | `.agents/protocols/*.md` |
| ロール → エンジンの割り当て | `agents.yml` |
| 汎用の評価・追跡の仕組み | `harness/` |
| コンペ固有の実装 | `competition/` |
| 実験記録 | `experiments/<id>/`(`config.*`, `metrics.json`, `README.md`) |
| 知識ベース | `wiki/`(`Research/`, `Science/`, `Experiment-Log.md`) |

## 作業の型

- ブランチ名: 実験は `exp/<issue番号>-<slug>`、それ以外は `infra/...` `fix/...` `docs/...`
- 実験 ID: `<issue番号>-<slug>`(ブランチ名から `exp/` を除いたもの)
- 並列で作業するときは git worktree を使う(`scripts/run-agent.sh` が `.worktrees/` に作る)
- PR 本文は `.github/pull_request_template.md` の見出しを使う(CI が検査する)

## コマンド

```bash
uv sync                                   # 依存の導入
uv run ruff check . && uv run ruff format --check .
uv run pytest
uv run python -m harness.eval.run --pred <pred.csv> --truth <truth.csv> --exp-id <id>
scripts/gpu-run.sh <exp-id> -- <command>  # GPU ジョブをキューに積む
scripts/run-agent.sh <role> <issue|pr番号> [engine]
scripts/idea-review.sh <issue>... | --all  # アイデアの批判的レビュー(科学者 → DS → 起票者)
```

## 状態ラベル(要約)

`status:idea → status:discussion(科学者と DS の批判的レビュー → review:*) → status:triaged → (人間が approved:ready を付与) → status:ready → status:in-progress → status:in-review → close (result:adopted / rejected / inconclusive)`

批判的レビューの手順は `.agents/protocols/idea-review.md`。起動ラベル `run:<role>` を付けると、self-hosted runner がそのロールを起動します(P1 以降)。
