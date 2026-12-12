# Kaggle エージェントループ設計書 v0.1(CASMI 2026 で初適用)

- 目的: **他コンペでも使い回せる基盤**を作り、短期では **CASMI 2026 で銅メダル**を狙う
- 対応エージェント: Claude Code / Codex(どちらでも同じ状態遷移で動く)
- 管理: GitHub(個人・Private・**Free プラン**)。アイデア = Issue + Project、実験結果 = PR、知識 = リポジトリ内の `wiki/`
- 実行環境: **WSL2(Ubuntu)+ CUDA**、RTX 5060 Ti。リポジトリは WSL 側(`~/work/`)に置く
- 設計方針: 共通原則は最小限にし、細則は各ロールに任せる。**機械的に検査できるものは CI で強制し、エージェントの注意力に頼らない**

2026-12-07 の運用結果をもとに、評価比較・実験ログ・自動起動の改善を提案している。[実験ハーネスの改善提案](harness-improvement-proposal.md)

---

## 1. 全体構造

### 1.1 三層に分ける

| 層 | 担い手 | 中身 |
|---|---|---|
| **強制層** | GitHub Actions・hooks・テンプレート | lint、テスト、データ混入防止、PR 様式、評価結果の検証、ラベル同期 |
| **判断層** | 6 ロールのエージェント | 調査、仮説、実装、レビュー、優先度付け |
| **承認層** | 人間 | 着手承認、merge、Kaggle 提出、評価ハーネスの変更 |

原則として、判断層に書くルールは「判断が必要なもの」だけにする。守ったかどうかを機械で確かめられるルールは、強制層に移す。

### 1.2 グラフ = GitHub 上の状態機械

```mermaid
stateDiagram-v2
    direction LR
    [*] --> idea: アイデア出し / 調査者 / 科学者 が Issue 起票
    idea --> discussion: 科学者 → DS が Issue 上で批判的レビュー(最大2ラウンド)
    discussion --> discussion: review:revise → 起票者が応答・改訂
    discussion --> triaged: review:go / split → 優先順位付け(スコアを Project に記入)
    discussion --> dropped: review:reject
    triaged --> ready: 【人間】着手承認
    ready --> in_progress: DS がブランチを作成・draft PR
    in_progress --> eval_done: GPU キュー → 評価ハーネス → CI が結果をコメント
    eval_done --> in_review: CI 緑なら reviewer を起動
    in_review --> in_progress: changes requested
    in_review --> done: 【人間】merge(採用)または close(棄却)
    done --> [*]: 学びを Wiki へ・result ラベルを付与
    triaged --> dropped: 重複・低優先度
```

- **外側ループ(戦略、1日1回)**: 調査者・科学者 → アイデア出し → **批判的レビュー(科学者 ↔ DS、`scripts/idea-review.sh --all`)** → 優先順位付け → 人間が ready を選ぶ
- **批判的レビュー**: GPU 7時間と人間の承認を、検証に値する仮説だけに使うための関門。手順・書式・判定の集計規則は `.agents/protocols/idea-review.md`。判定(`review:*`)は CI がコメントのマーカーから集計する
- **内側ループ(実験、1 Issue = 1 PR)**: DS → GPU キュー → 評価ハーネス → CI → レビュワー → 人間が merge / close
- **夜間**: ready の Issue を DS が順に処理し、学習ジョブは GPU キューで直列実行する。朝、人間はレビュー済みの PR を確認する

### 1.3 状態の表現(ラベル + Project フィールド)

ラベルは `.github/labels.yml` を正とし、Actions で同期する。

| 種類 | ラベル |
|---|---|
| 状態 | `status:idea` `status:discussion` `status:triaged` `status:ready` `status:in-progress` `status:in-review` |
| 結果 | `result:adopted` `result:rejected` `result:inconclusive` |
| レビュー判定(CI が付与) | `review:go` `review:revise` `review:reject` `review:split` |
| 種別 | `kind:idea` `kind:research` `kind:infra` `kind:bug` `kind:submission` |
| 起動 | `run:researcher` `run:scientist` `run:ideator` `run:prioritizer` `run:ds` `run:reviewer` `run:idea-review`(付与すると Actions がそのロールを起動) |
| 人間専用 | `approved:ready` `approved:eval-change` `approved:submit`(**エージェントは付けない**。CI が付与者を検証) |

> **エージェント用の GitHub アカウント(machine user)を分けることを推奨する(P1)。** 同じアカウントで動かすと、`approved:*` を付けたのが人間かエージェントかを CI で区別できない。bot アカウントを collaborator として追加し、そのアカウントの fine-grained PAT をエージェントに渡す。これで「付与者 = オーナー本人」の検証が意味を持つ。

Project v2 のフィールド: `Status` / `Score` / `Expected gain` / `Confidence` / `Cost (S/M/L)` / `Engine (claude/codex)` / `CV` / `LB` / `Exp ID`

---

## 2. ロール

各ロールの細則は `.agents/roles/<role>.md` に置き、**ロール自身が更新してよい**(PR 経由)。ここで定めるのは責務と成果物だけにする。

| ロール | 責務 | 入力 | 成果物 |
|---|---|---|---|
| **調査者** | 論文、Kaggle の Discussion・公開 Notebook、ツールや DB の調査 | 外部情報・Wiki | Wiki `Research/*`、`kind:research` Issue |
| **科学者** | MS/MS のドメイン知識(付加イオン、分子式、フラグメンテーション、候補 DB)、評価結果の誤り分析 | 評価の詳細出力・Wiki | Wiki `Science/*`、仮説付きの Issue |
| **アイデア出し** | 調査・誤り分析・過去の結果から、検証可能な仮説を作る。既存 Issue と重複していないか確認する | Wiki・Issue 一覧 | `status:idea` の Issue(テンプレート準拠) |
| **優先順位付け** | `Score = 期待改善幅 × 確信度 ÷ コスト` を付ける。GPU 予算と締切を考慮して上位を人間に提案する | `status:idea` | Project のフィールド、`status:triaged`、日次の提案コメント |
| **DS(開発)** | 実装、実験の実行、提出物のパッケージング(オフライン化・Dataset 化) | `status:ready` | PR、`experiments/<id>/` |
| **レビュワー** | リーク、妥当性、再現性、Kaggle 上で実行できるか(時間・オフライン)を確認する。**実装と別のエンジンで行う** | PR・CI 結果 | PR レビュー |
| *(非エージェント)評価ハーネス* | 固定された CV で MRR@25 を計算する | 予測結果 | `metrics.json`、誤り分析用の詳細 |
| *(非エージェント)GPU キュー* | 学習・推論ジョブを直列に実行する(RTX 5060 Ti 16GB は1枚のため) | ジョブ | ログ、成果物 |

**エンジンの割り当て**(初期値、`agents.yml` で変更可):実装を Codex が担当したらレビューは Claude、逆も同様にする。調査・科学者・アイデア出し・優先順位付けはどちらのエンジンでも動くようにしておく。

---

## 3. 共通原則

正本は [AGENTS.md](../AGENTS.md#共通原則) の 10 項目。ここには複製しない(二重管理を避ける)。判断の細則は各ロールのファイルに書く。

---

## 4. 強制層(GitHub Actions / hooks)

| チェック | 実装 | 走る場所 |
|---|---|---|
| lint・format・型 | ruff(+ pyright は任意) | GitHub-hosted |
| テスト | pytest(評価指標の単体テストは必須) | GitHub-hosted |
| データ・重みの混入防止 | 大きさ上限、`data/` `*.parquet` `*.ckpt` などのパスを拒否、gitleaks | GitHub-hosted |
| PR 様式 | 必須セクション(仮説 / 変更 / 結果 / 結論)と `Closes #` の有無 | GitHub-hosted |
| 実験結果の検証 | `metrics.json` のスキーマ検証、main のベースラインとの差分表を PR にコメント | GitHub-hosted |
| 評価ハーネスの保護 | `harness/eval/` や CV 分割、`COMPETITION.md` が変わった PR は、人間が `approved:eval-change` を付けるまで失敗させる(付与者を API で確認) | GitHub-hosted |
| ラベル・Project 同期 | labels.yml の同期、Issue 起票時に Project へ追加 | GitHub-hosted |
| 実験ログ追記 | PR の merge / close 時に `wiki/Experiment-Log.md` へ一行追記(棄却も残る) | GitHub-hosted |
| エージェントの起動 | `run:*` ラベルまたはメンション → `claude -p` / `codex exec` | **self-hosted(ローカル PC)** |
| ローカルの防御 | Claude: `.claude/settings.json` の deny で `kaggle competitions submit` と `gh pr merge` を拒否。Codex: sandbox と承認設定 | ローカル |

> **Free プランの制約:** Private リポジトリではブランチ保護・ルールセットが使えないため、**CI が赤くても merge 自体は止められない。** そこで、merge は人間だけが行い、merge 前に CI の緑を確認する運用とする。エージェント側は deny 設定で merge を物理的に禁止する。GitHub-hosted runner の枠は月 2,000 分なので、CI は軽く保つ。

---

## 5. Claude / Codex 両対応の仕組み

```
AGENTS.md                 # 正本(Codex はそのまま読む)
CLAUDE.md                 # "@AGENTS.md" の1行だけ
COMPETITION.md            # コンペ固有の事実(指標、制約、締切、ライセンス)
agents.yml                # ロール → エンジン・モデル・起動方法の対応
.agents/roles/*.md        # ロールの正本(細則はロールが育てる)
.agents/skills/*/SKILL.md # 共通スキル(Agent Skills 形式)
.claude/agents/*.md       # 薄いラッパー:「.agents/roles/<role>.md を読んで従え」
.claude/skills -> ../.agents/skills   # シンボリックリンク(WSL 上で運用)
scripts/run-agent.sh      # run-agent <role> <engine> <issue|pr> で両エンジンを同じ入口から起動
```

- 起動の入口を `scripts/run-agent.sh` に一本化する。ローカル CLI、スマホ、Actions のどこから呼んでも同じ挙動になる。
- 並列で作業するときは、Issue ごとに git worktree を作る(`exp/<issue#>-<slug>`)。

---

## 6. リポジトリ構成(汎用部分とコンペ固有部分を分離)

```
harness/                  # ★汎用(コンペ後にテンプレートとして切り出す)
  eval/                   #   評価ハーネスのインターフェース
  queue/                  #   GPU キュー
  tracking/               #   experiments/ のスキーマ、比較表の生成
.github/  .agents/  scripts/  AGENTS.md   # ★汎用
competition/              # ☆CASMI 固有
  eval_impl.py            #   MRR@25(RDKit で互変異性体を正規化 → InChIKey14)
  cv_split.py             #   InChIKey14 または骨格単位の分割(train / val の重複を防ぐ)
  src/  notebooks/
COMPETITION.md            # ☆CASMI 固有
experiments/<id>/         # config・metrics.json・メモ(重みは置かない)
wiki/                     # 知識ベース(Research/ Science/ Experiment-Log.md)
```

**Wiki の扱い:** Free プランの Private リポジトリでは GitHub Wiki が使えない。そこで `wiki/` フォルダを知識ベースにする。エージェントが grep しやすく、PR のレビューにも乗るという利点もある。`wiki/` 以下の更新(調査メモ・科学メモ)は main への直接 commit を許可する。CI のデータ混入チェックは push でも走る。

**方針:** 今は1リポジトリで進め、12/14 以降に `harness/ .github/ .agents/ scripts/ AGENTS.md` を Template Repository として切り出す。

---

## 7. Kaggle 固有の考慮(COMPETITION.md に書く項目)

- 推論はオフライン。モデルと候補 DB は Kaggle Dataset として事前に用意し、実行時間の上限に収める
- 1日の提出回数の上限。Public LB への過学習を避けるため、**判断は CV を主、LB を従**にする
- 最終提出の2本は「CV 最良」と「性質の異なる頑健な案」で選ぶ
- 学習データ(公開ライブラリ)とテストデータ(timsTOF)の分布の違い
- データライセンス CC BY-NC。外部データや事前学習済みモデルの利用規約
- 締切: **エントリー/チームマージ 12/7**、最終提出 12/14

---

## 8. 未決事項

- [ ] エージェント用 bot アカウントを作るか(§1.3)
- [ ] `gh auth refresh -s project`(Project v2 の操作に必要。現在のトークンには project スコープがない)
- [ ] `COMPETITION.md` の「要確認」項目を公式ページで埋める
