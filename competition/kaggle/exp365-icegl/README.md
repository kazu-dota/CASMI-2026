# exp365-icegl — 0.512 パイプライン + NLC + ICEBERG/GLACIER の異性体並べ替え(#31)

- 出典: [casmi26 exp365 parent512 icegl065 r1lock](https://www.kaggle.com/code/adityaraj0612/casmi26-exp365-parent512-icegl065-r1lock)(adityaraj0612、Kaggle Notebook / Apache 2.0、Public 0.514)
- 変更点: コードは変えていない。出力を除去し、`kernel-metadata.json` を自分のアカウント用の非公開 Notebook(`kazu02/casmi26-exp365-icegl`)に書き換えた。実行環境(docker_image)は baseline-v0 と同じものに固定
- baseline-v0 との差(セル単位で確認済み):
  - NPX の重み `NPX_LAM` 0.35 → 0.38
  - NLC のセルを追加(中性脱離の整合性。2〜25位だけを並べ替え、1位は動かさない)
  - 最後に ICE+GL のセルを追加(ICEBERG 2.1 と GLACIER の予測スペクトル。同じ分子式のグループ内で、2〜25位を `1/rank` + 0.65·z(ICE) + 0.65·z(GL) で並べ替え、1位は固定)
- 追加の Dataset: `ahmedberatozer/casmi26-glacier`、`ahmedberatozer/casmi26-iceberg`

## 操作

```bash
scripts/kaggle-push.sh competition/kaggle/exp365-icegl
kaggle kernels status kazu02/casmi26-exp365-icegl
# 提出は人間のみ
kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra \
  -k kazu02/casmi26-exp365-icegl -f submission.csv -v <version> -m "exp365-icegl (#31)"
```
