# CASMI 2026｜質量スペクトルから分子構造を推定する

[Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard) で **最終925位、Private 0.372**。Public は950位、0.532でした。

正解の構造が候補に入らない場合と、候補にはあるのに順位が低い場合を分けて調べました。公開手法の再現から、候補生成、異性体の識別、複数モデルの順位統合までの記録です。

| 読みたい内容 | 入口 |
| --- | --- |
| 何を試し、どこで失点したか | [9実験の比較と実行例](showcase/README.md) |
| 手元で正解が9問増えたのに、本番で得点が伸びなかったのはなぜか | [図解スライド全14枚を開く](https://kazu-dota.github.io/CASMI-2026/showcase/talk.html) |
| 手元の改善が最終評価に移らなかった理由 | [振り返りと次の検証計画](showcase/retrospective.md) |
| 公開用ファイルの切り出し方 | [配布手順](docs/public-export.md) |

Python 3.11 以上で `python showcase/demo.py` を実行すると、架空の候補を使って順位の変化を確認できます。競技データや GPU は不要です。

<details>
<summary>開発者向けの実験基盤と運用手順</summary>

## Kaggle エージェントループ基盤

Kaggle「Enveda CASMI 2026」(LC-MS/MS → SMILES、MRR@25)を、Claude Code と Codex のマルチエージェントで進めるためのリポジトリです。
コンペ固有の部分(`competition/`、`COMPETITION.md`)と汎用の基盤(`harness/`、`.github/`、`.agents/`、`scripts/`)を分けてあり、後者は他のコンペでも使い回す前提です。

- 共通原則: [AGENTS.md](AGENTS.md)(Claude は [CLAUDE.md](CLAUDE.md) から取り込む)
- 設計の詳細: [docs/design.md](docs/design.md)
- コンペの事実: [COMPETITION.md](COMPETITION.md)
- 他のコンペで使う場合は [汎用 ZIP の配布手順](docs/experiment-loop-release.md) を参照してください。

## 全体像

GitHub の Issue / PR / ラベルを「状態」とし、エージェントはその状態を読み書きするだけにしています。
機械的に検査できることは CI が強制し、着手・merge・提出の判断は人間が行います。

```mermaid
flowchart LR
    subgraph OUTER["外側ループ(戦略 / 1日1回)"]
        R["調査者<br/>researcher"]
        S["科学者<br/>scientist"]
        I["アイデア出し<br/>ideator"]
        P["優先順位付け<br/>prioritizer"]
    end

    subgraph INNER["内側ループ(実験 / 1 Issue = 1 PR)"]
        DS["データサイエンティスト<br/>data-scientist"]
        Q[["GPU キュー<br/>scripts/gpu-run.sh"]]
        EV[["評価ハーネス<br/>harness.eval.run → metrics.json"]]
        CI[["CI<br/>lint / test / guard / pr-policy"]]
        RV["レビュワー<br/>reviewer(実装と別エンジン)"]
    end

    subgraph KNOW["知識(wiki/)"]
        W1[("Research/ ・ Science/")]
        W2[("Experiment-Log.md<br/>CI が自動追記")]
    end

    H1{{"人間ゲート①<br/>approved:ready"}}
    H2{{"人間ゲート②<br/>merge / close"}}
    H3{{"人間ゲート③<br/>Kaggle 提出"}}

    R --> W1
    S --> W1
    W1 --> I
    W2 --> I
    I -- "Issue: status:idea" --> P
    P -- "status:triaged + スコア" --> H1
    H1 -- "status:ready" --> DS
    DS -- "exp/番号-slug + draft PR" --> Q --> EV --> CI
    CI -- "赤: 作業者が修正" --> DS
    CI -- "緑: run:reviewer" --> RV
    RV -- "changes requested" --> DS
    RV -- "採否の推奨" --> H2
    H2 -- "result:* を付与" --> W2
    H2 -- "採用案" --> H3
    S -. 誤り分析 .-> EV
```

### 状態遷移(ラベル)

```mermaid
stateDiagram-v2
    direction LR
    [*] --> idea: Issue 起票(テンプレート)
    idea --> triaged: prioritizer がスコア付け
    triaged --> ready: 人間が approved:ready(CI が status を更新)
    ready --> in_progress: 実験 PR を open(CI が更新)
    in_progress --> in_review: draft 解除(CI が更新)
    in_review --> in_progress: changes requested
    in_review --> adopted: 人間が merge → result:adopted
    in_review --> rejected: 人間が close → result:rejected
    triaged --> dropped: 重複・低優先度
    adopted --> [*]: Experiment-Log に自動記録
    rejected --> [*]: Experiment-Log に自動記録
```

### 誰が何を強制するか

```mermaid
flowchart TB
    subgraph ENF["強制層(仕組み)"]
        A1["ci.yml: ruff / pytest / データ・重み・秘密の混入防止 / gitleaks"]
        A2["pr-policy.yml: PR 本文の見出し / Closes #n / metrics.json の検証 / 保護パスの承認 / 比較表コメント"]
        A3["lifecycle.yml: ラベル状態の自動遷移 / Experiment-Log 追記"]
        A4["labels.yml: .github/labels.yml との同期"]
        A5[".claude/settings.json: merge・提出・force push を拒否"]
    end
    subgraph JDG["判断層(エージェント)"]
        B1["6 ロール: .agents/roles/*.md<br/>(細則はロール自身が育てる)"]
    end
    subgraph APR["承認層(人間)"]
        C1["approved:ready / approved:eval-change / approved:submit<br/>merge・Kaggle 提出"]
    end
    ENF --> JDG --> APR
```

## エージェントの起動

```bash
# 入口は1つ。engine を省略すると agents.yml の割り当てを使う
scripts/run-agent.sh <role> <issue|pr番号> [claude|codex]
```

| 起動の方法 | 使う場面 |
|---|---|
| ローカルの CLI(WSL 内の tmux) | 日中の対話的な作業 |
| Claude Code Remote Control / ChatGPT アプリの Codex | 外出先からスマホで操作する |
| Issue / PR に `run:<role>` ラベル(self-hosted runner) | 夜間の長時間タスク、ロールの連鎖(リポジトリ変数 `AGENT_DISPATCH=true` で有効化) |

## セットアップ(WSL2)

```bash
uv sync
uv run pytest
sudo apt install -y task-spooler tmux   # GPU キュー
```

## ディレクトリ

| パス | 中身 | 種別 |
|---|---|---|
| `AGENTS.md` `.agents/` `.claude/` `agents.yml` | 原則・ロール・エンジン割り当て | 汎用 |
| `harness/` | 評価インターフェース、metrics スキーマ | 汎用 |
| `scripts/` `.github/` | CI・状態遷移・起動スクリプト | 汎用 |
| `competition/` `COMPETITION.md` | CASMI の指標・CV・実装 | コンペ固有 |
| `experiments/<id>/` | 実験ごとの設定と metrics.json | 記録 |
| `wiki/` | 知識ベース | 記録 |

> 競技データ(CC BY-NC 4.0)とモデルの重みはコミットしません。CI が検査します。

</details>
