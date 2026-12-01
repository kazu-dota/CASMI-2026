# wiki — 知識ベース

Free プランの Private リポジトリでは GitHub Wiki が使えないため、このフォルダを知識ベースにする。

## 学習の入口

- [CASMI 2026 学習ロードマップ](Science/casmi-learning-roadmap.md) — LC-MS/MS の基礎から、予測の評価と誤り分析まで。

## ページの構成

| 場所 | 書く人 | 中身 |
|---|---|---|
| `Research/<topic>.md` | 調査者 | 出典・要点・示唆・信頼度 |
| `Science/<topic>.md` | 科学者 | 誤り分析、ドメイン知見 |
| `Experiment-Log.md` | **CI が自動追記** | PR の採否と CV(手で編集しない) |
| `Decisions.md` | 人間・優先順位付け | 方針の決定と理由 |
| `Strategy.md` | 人間・エージェント | 現状の整理と次の方針の提案(日付ごとに追記。承認されたら `Decisions.md` へ) |

- `Research/` `Science/` `Decisions.md` の更新は、main への直接 commit を許可する(PR 不要)
- 1ファイル1トピック。古くなった内容は消さずに「更新: 日付」で追記する
