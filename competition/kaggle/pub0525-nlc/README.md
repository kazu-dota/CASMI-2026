# pub0525-nlc — 公開 0.520 系(V66AG 0.517 + 類似体チャネル + NLC + 式の合意の重ね + ICE+GL)の再現(#58)

- 出典: [CASMI26 pub0525 nlc](https://www.kaggle.com/code/panyizhouhahaha/casmi26-pub0525-nlc)(panyizhouhahaha、Kaggle の公開 Notebook / Apache 2.0、Public 0.520 を 2026-12-04 にページで確認)
- 系譜(Notebook 冒頭の記述): José Pedro Solano の V66AG(Public 0.517)→ dennis6886 の公開再現 → exp375 の追加3つ(NLC、式の合意の重ね、ICE+GL の守りつき版。adityaraj0612 ほか)
- 取得: `kaggle kernels pull panyizhouhahaha/casmi26-pub0525-nlc -m`(2026-12-04)。Notebook の sha256 は `0af79d77924f9ada46707d9b520b91284c300e1ec1726c2fb69813e242c47990`
- 変更点: コードは変えていない。`kernel-metadata.json` だけを、自分のアカウント用の非公開 Notebook(`kazu02/casmi26-pub0525-nlc`)に書き換えた(`id_no` を除き、`is_private: true`)。実行環境(docker_image、T4、インターネット無効)は出典と同じで、baseline-v0 とも同じ
- 実行時間: commit 実行(smoke、可視のダミーテスト 400 分子)は、2026-12-04 に version 1 が完了(待ち 約70分、実行 約47分、エラーなし)。採点用の再実行は、出典の記述と baseline-v0 の実績から 6〜8.75 時間の見込み。Notebook 内に 8.75 時間の時間ガードがある
- commit 実行の確認(ログと出力から): 足された 6 セルはすべて動いた。類似体チャネルは FPNet の対数確率の照合が一致(相関 1.0000)し、290 分子の候補を書き出した。NLC は適用、VT は 12 分子で失敗 0、式の合意の重ねは 10 リストを変更(1位の変更 1)、ICE+GL は 11 分子を並べ替えて自己検査 ok。`submission.csv` は 400 行(候補は 1〜25 個)。可視のテストはダミーなので、中身は効果の参考にならない

## baseline-v0 との差(セル単位で、展開後のソースを比べて確認済み)

Notebook は37個のコードセルで、大きいセルは lzma + base85 で詰められ、実行時に sha256 を検査して展開される(出典の記述: 「source-size limit に収めるため可逆に詰めた」)。詰められた21セルを展開し、sha256 の一致と、`import` 先が標準ライブラリ・Kaggle 上の Dataset だけであること(外部通信なし。`subprocess` は自前のステージ実行と、オフラインの `pip install --no-index` だけ)を確認した。

- **baseline-v0 とソースが同一: 31セル**。baseline-v0 の本体(ステージ 5〜8d、ExtLib、P5 tail、FR 3-25、APRIOR、UNIQ、NPX、E180X)と、仮想天然物の層(VT、`casmi26-vt0`)。NPX の重みは baseline-v0 と同じ 0.35(#31 の exp365 は 0.38)
- **足されたもの: 6セル**

| セル | 内容 | 由来 |
|---:|---|---|
| 31 | 解析コード4本(`analog_core.py`、`analog_fpnet.py`、`analog_gen.py`、`frag_rescore.py`)と LightGBM の重み `analog_ranker3.txt`(1.06MB)を、sha256 検査つきで展開する | V66AG の公開 Output |
| 32 | 類似体チャネル。質量差が既知の生体変換(水酸化、メチル化、配糖体化、アシル化など)だけ違うライブラリの近傍スペクトルに、その変換を全部位で当てて候補を作り、LightGBM で並べる。`ANALOG_MODE='dump'` なので、候補を書き出すだけで、リストは直接は変えない | V66AG |
| 33 | NLC(中性脱離の整合性)。2〜25位だけを並べ替え、1位は動かさない | exp365 と同一のセル |
| 35 | VT × 類似体の合意。VT が動いた分子で、類似体チャネルも同じ候補を挙げたら、点数に加点して VT の合流をやり直す | V66AG |
| 36 | 式の合意の重ね。上位25の候補を、質量の一致、上位10の式の合意、文献数(PubMed)・LOTUS の参照・PubChem の物質数・天然物フラグの「記録の多さ」で並べ直す。リストの1位を動かすのは、順位4位以下の候補が勝ったときだけ | 公開のオーバーレイ(作者は題名に明記なし) |
| 37 | ICEBERG 2.1 + GLACIER による、同じ分子式の異性体の並べ替え。1位を守る版(`H1N1`)で、8.75 時間の時間ガードと、失敗時は元の `submission.csv` を保つ設計 | exp355 / exp365 の系列 |

- 入力 Dataset は18個。#31 の exp365 と同じ顔ぶれで、baseline-v0 の16個に `ahmedberatozer/casmi26-glacier` と `ahmedberatozer/casmi26-iceberg` を足したもの。新しい Dataset は増えない。類似体チャネルの解析コードと重みは Notebook の中に入っている
- 式の合意の重ね(セル36)は、`casmi26-v2-pool`、`casmi26-v4b-models`、`casmi26-pubchem-popularity-prior` の中のファイルを `rglob` で1つずつ探す。複数見つかる・見つからないと、このセルは例外で止まる(try で囲っていない)。commit 実行で確かめる

## 操作

```bash
scripts/kaggle-push.sh competition/kaggle/pub0525-nlc      # push(commit 実行が始まる)
kaggle kernels status kazu02/casmi26-pub0525-nlc
kaggle kernels output kazu02/casmi26-pub0525-nlc -p <dir>   # submission.csv とログ
# 提出は人間のみ(approved:submit の後)
kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra \
  -k kazu02/casmi26-pub0525-nlc -f submission.csv -v <version> -m "pub0525-nlc (#58)"
```

## 注意

- 資格(eligibility): 入力 Dataset と、Notebook に埋め込まれた重み(`analog_ranker3.txt`)は、学習コードが付いていない。ホストの判断待ち(#14 の 2026-12-04 のコメントを参照)。
- Public の約130分子で、1分子は 0.004〜0.008。baseline-v0(0.512)との差 0.008 は、1〜2分子ぶんで、隠しテストでの改善を保証しない。
- 同点は提出の早い順(#29)。
