# baseline-v0 — 公開 0.512 パイプラインの再現

- 出典: [CASMI26 LB 0.512 | Parent-Spectrum Evidence](https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence)(ishankarnick、Kaggle Notebook / Apache 2.0)。系譜は junlaii の casmi26-v35-kmax1(alexchilton による公開コピー経由)
- 変更点: コードは変えていない。出力を除去し、`kernel-metadata.json` を自分のアカウント用の非公開 Notebook(`kazu02/casmi26-baseline-v0`)に書き換えただけ
- 実行環境: GPU T4、インターネット無効。依存 Dataset は16個(合計約92GB)
- 実行時間: コミット実行(smoke、可視12分子)は10〜25分、採点用の再実行は6〜7時間

## 操作

```bash
scripts/kaggle-push.sh competition/kaggle/baseline-v0      # push(コミット実行が始まる)
kaggle kernels status kazu02/casmi26-baseline-v0
# 提出は人間のみ(approved:submit の後)
kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra \
  -k kazu02/casmi26-baseline-v0 -f submission.csv -v <version> -m "baseline-v0"
```

## このパイプラインについて分かっていること(公開 Notebook の記述から)

- Public LB はおよそ130分子。1位に正解があると +0.0076、2位から1位に上がると +0.0038
- 0.509 版の内訳: rank 1 のみで 0.464、rank 1〜2 で 0.500、25件すべてで 0.509 → **失点の大半は「候補に正解が入っていない」こと**(再ランキングでは取り戻せない)
