# Decisions

| date | 決定 | 理由 |
|---|---|---|
| 2026-11-30 | GitHub Free・Private。知識は `wiki/` フォルダに置く | Private の GitHub Wiki は Pro が必要なため |
| 2026-11-30 | 開発環境は WSL2(Ubuntu)+ CUDA | tmux・シンボリックリンク・runner・GPU キューを統一するため |
| 2026-11-30 | グラフは GitHub ラベル駆動の状態機械とし、機械的なチェックは CI で強制する | 最小構成で両エンジンに対応し、エージェントの注意力に頼らないため |
