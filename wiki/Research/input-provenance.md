# 提出候補の入力 Dataset の来歴・ライセンスの棚卸し(#14)

- 調査日: 2026-12-04 / 対象: baseline-v0(0.512)、exp365-icegl(#31、PR #32、0.514)、pub0525-nlc(#58、PR #59、0.520)
- 方法: Notebook はダウンロード・実行せず、リポジトリ内の Notebook(埋め込みの 0.465 パイプラインと詰められたセルを展開したもの)を読んだ。Kaggle は組み込みブラウザで Dataset・Notebook・Discussion のページと、サインイン不要の公開 API(`/api/v1/datasets/view`、`/api/v1/datasets/list`、`/api/v1/kernels/pull`)を読んだ。Dataset のファイルはダウンロードしていない。
- 目的: 「最終2本のうち1本を、来歴が検証できる入力だけの案にするか」を人間が決める材料。**ホストの回答はまだない**(762314、764288 はどちらも未回答)。

## 記号(出どころの区別)

| 記号 | 意味 |
|---|---|
| **[頁]** | Kaggle のページ・API から読み取れた事実(説明文・ライセンス欄・版の履歴・ファイル一覧) |
| **[コ]** | リポジトリの Notebook のコードを読んで確かめた事実 |
| **[ホ]** | ホスト(David Healey、Marie Killian)の書き込み。ページで読んだもの |
| **[分]** | 参加者の分類・主張。ホストの判断ではない |
| **[推]** | 自分の推測。確かめていない |

## 要点

1. **[コ] 3候補の入力はほぼ同じ。** baseline-v0 の16個に、exp365 と pub0525 は `ahmedberatozer/casmi26-glacier` と `casmi26-iceberg` の2個を足しただけ。3つとも `popwenman/casmi26-scorer-train-v80` の出力(Notebook)を読む。pub0525 だけ、V66AG の解析コード4本と LightGBM の重み `analog_ranker3.txt` を Notebook の中に持つ。
2. **[コ] 土台は `casmi26-attributed-v4g-reproduction-assets`(束ね Dataset)。** 埋め込みの 0.465 パイプライン(2つのエンジン、PubChem 経路、候補プール)は、ほぼすべてをこの束ねから読む。後段(P5 tail、UNIQ、VT、類似体チャネル、式の合意の重ね)も、束ねの中の `casmi26-v2-pool`・`casmi26-v3-models`・`casmi26-v4b-models` を読む。
3. **[分] 参加者の分類(764460 のコメント)で高リスクの5個は、3候補すべてが使っている。** v80 の学習 Notebook も高リスクに入っている(ただし分類が挙げたのは別のスラッグ。後述)。
4. **[頁] ライセンスの問題は小さい。** 18個のうち、表記が Unknown なのは3個(`casmi26-scorer-v2-model`、`catalogue-experiment-saner`、`rdkit-2026-3-3-wheel`)。ほかは CC BY-NC-SA 4.0、Apache 2.0、または説明文に条件を書いた Other。**NIST のスペクトルを含むと書いたページはない。** 問題は「学習・生成コードと許可データで再現できるか」のほう。
5. **[推] 「来歴が検証できる入力だけ」の案は、今の3候補から入力を外しても作れない。** 束ね Dataset を外すと、候補プールもエンジンもなくなり、Notebook が動かない。別のパイプラインを作ることになり、その LB は誰も測っていない(後述の見積もり)。
6. **[ホ] 片方の提出が失格になっても、もう片方は自動では失格にならない**(756893、Marie Killian)。保険の枠は意味がある。

## ホストの規則(ページで読んだもの)

| Discussion | 書き込み | 内容 |
|---|---|---|
| [750330](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330) | David Healey(約2か月前) | 非商用の条件付きでも、公開で自由に入手できる外部データは使える。公開でない・自由に入手できない・独占のデータは規則違反。NIST は不可で、モデルの重みなどの派生物も再配布できない。ホストは全解を検査し、違反者を除外する権利を持つ。 |
| 750330 のコメント | Marie Killian(12日前、11/22 ごろ) | 公開チェックポイントは使ってよい。ただし学習コードと許可データが入手でき、モデルと最終解が再現できる責任は使う側にある。乱数の種による違いは許容する。 |
| [745072](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745072) | David Healey(約2か月前) | `train.parquet` は公開データの集成として扱ってよい。`train.parquet` 由来でだけ非商用になる Dataset は使える。PubChem・COCONUT も使える。懸念は NIST や装置メーカーの独占ライブラリ。 |
| 745072 のコメント | Marie Killian(約2か月前・約1か月前) | 第三者の重みは、元の学習コードと許可データを付けられる場合だけ使える。`casmi26-fpnet-full1` と `prvsiyan/casmi26-ranker-features` について「元の学習コードがなければ eligible ではない。自前のコードで同等のものを学習し直せば規則を満たす」。 |
| [756893](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756893) | David Healey(23日前・18日前)、Marie Killian(12日前) | 再現できない中間生成物を読む解は再現可能ではない。「train.parquet で学習した」という記述だけでは不十分。**ビット単位の一致は要らず、妥当な差(reasonable delta)で再現できればよい。** 許可データから自前のコードで表を作り直すのはよい。**片方の提出が失格でも、もう片方は自動では失格にならない。** |
| [761460](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761460) | Marie Killian(6日前) | **使わないファイルは再現しなくてよい。** 使う Dataset と中間生成物を再現するためのコードと許可データには責任を持つ。 |

未回答の質問: [762314](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/762314)(品目ごとの可否、Q1〜Q8)、[764288](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/764288)(4品目の可否と、締切前の裁定の有無)。読んでいないホストの回答: 746430、750612、753662、760328、760376、763616(参加者が引用しているもの)。

## 表1: 各入力のページから読めた事実 [頁]

版は「版の数、初版日 → 最終更新日」。日付は API の値(UTC)。

| # | 入力 | 所有者 | 説明に書かれた来歴 | ライセンス表記 | 学習・生成コード | 版 |
|---:|---|---|---|---|---|---|
| 1 | `samartalwar/casmi-2026-spectral-library-massbankharmonized` | samartalwar | 公開の MassBank-data(GitHub)をパースして整形。ND(改変禁止)の 149 件は除外。各記録の元ライセンスを列に残す。手順6段を文章で記載 | CC BY-NC-SA 4.0 | スクリプトは同梱なし(ファイルは3個)。手順は文章のみ | 1、09-17 |
| 2 | `sanpier/casmi-spectrum-model-v1` | Saner Turhaner | 競技用の事前学習済みのスペクトル–構造モデル。学習データの明記はない。「`prepare.py` の修正は、チェックポイントの独立な再現を意味しない」「元の revision と学習記録なしに正確な再現は保証しない」と自ら書く | Apache 2.0 | `train.py`、`prepare.py`、`config.json`、学習履歴、分割表を同梱 | 1、10-23 |
| 3 | `taeyangg4/casmi26-extlib-gnps-full` | taeyangg4 | GNPS MULTIPLEX-SYNTHESIS-LIBRARY-ALL の 194,652 行と、公開ライブラリ(GNPS、MassBank、MoNA、MSnLib など)の 3,929 行。行ごとに出典 ID とライセンス。GNPS-NIST14-MATCHES の 117 行を含み、NIST ライブラリ本体のスペクトルはないと記載 | CC BY-NC-SA 4.0(行ごとに上流の条件) | `BUILD.json`、`SHA256SUMS`。ビルドのスクリプト本体はファイル一覧にない | 1、11-09 |
| 4 | `dmitriigluzdov/casmi26-fold-safe-fpnet` | Dmitrii Gluzdov | 公開 FPNet の構造を `train.parquet` で学習。5つの同一性 fold を1つずつ抜いた5モデル | Other(重みは競技データの条件=非商用・帰属、スクリプトは Apache-2.0) | `train_fpnet.py`、`train_fivefold.py`、`make_split.py`、評価スクリプトを同梱 | 5、09-30 → 10-21 |
| 5 | `taeyangg4/casmi26-fr3to25-clean` | taeyangg4 | FRNet の重みを、自前の `fr_train_clean_v1.py` で `train.parquet` から学習。負例は train・公開構造 DB(COCONUT、LOTUS、PubChemLite、ChEBI、LIPID MAPS、NPAtlas など)・候補プール | CC BY-NC-SA 4.0 | `fr_train_clean_v1.py`、`train_provenance.json`、`SOURCE.md` を同梱 | 1、11-14 |
| 6 | `dmitriigluzdov/casmi26-natural-product-knowledge-table` | Dmitrii Gluzdov | LOTUS(2026-04-13 の凍結版)と NPAtlas v2024_09 を RDKit で計算し直し、PubChem の文献数を付けた 153,964 件。`external_reference_spectra/` は MassBank・MoNA・GNPS の公開スペクトル 1,384 件 | Other(LOTUS は CC BY 4.0、NPAtlas は CC BY-NC 4.0。全体は非商用・帰属) | `build_np.py` あり。`external_reference_spectra/` には `DOWNLOADS.csv`・`SOURCE_MANIFESTS.json` などがあるが、.py はない | 10、09-30 → 10-23 |
| 7 | `dmitriigluzdov/casmi26-natural-product-panel-benchmark` | Dmitrii Gluzdov | train の `enveda-np-examples` から 250 分子。候補と点数は Özer の公開パイプラインの出力 | Other(競技データの条件。リプレイ補助は Apache-2.0) | リプレイのスクリプトあり。候補表の生成は公開パイプライン | 10、09-30 → 10-20 |
| 8 | `dmitriigluzdov/casmi26-pubchem-popularity-prior` | Dmitrii Gluzdov | PubChem の公開ファイルを、PubChem tier(Özer の `casmi26-pubchem-tier`)と候補プールに行で合わせた文献数・物質数など。天然物の印と LOTUS の数は #6 から | Other(PubChem は NCBI の利用方針、LOTUS、NPAtlas は CC BY-NC) | `scripts/` にビルドのスクリプト(10-27 に移動したと記載)。tier そのものの生成は上流の `casmi26-pubchem-tier` | 一覧に10件(版番号は 13 まで)、09-30 → 10-27 |
| 9 | `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`(現題名「CASMI26 Public Models and Candidate Sets」) | Dmitrii Gluzdov | 公開 Kaggle 資源の無改変のコピー(フォルダ名=元の Dataset 名)と、自前のスペクトル–構造モデル `casmi26-spec2mol/`。`MANIFEST.json`・`ATTRIBUTION.md`・`SOURCE-LICENSES.md` に出典・条件・ハッシュ | CC BY-NC-SA 4.0(フォルダごとに元の条件を保持) | 自前モデルの学習コードは 10-28 に追加。コピー元の学習コードは上流次第(表3) | 9、09-28 → 10-28 |
| 10 | `bgunshui/casmi26-scorer-v2-model` | bgunshui | 説明なし。`README.md`(1.2 kB)はページのプレビューが読み込まれず、読めなかった(サインインが要る可能性。ダウンロードはしていない) | Unknown | `config_used.json`、`training_result.json` のみ。学習 Notebook `bgunshui/casmi26-scorer-train-public` は削除済み(#K の冒頭コメント、762314 の記述) | 1、11-02 |
| 11 | `ishankarnick/casmi-scorer-x1full` | Ishan Karnick | bgunshui の公開学習 Notebook と同じ構造・学習コード(Saner の scorer)で、`train.parquet` だけで 210 epoch | CC BY-NC-SA 4.0 | `config_used.json`、`refit_history.json`。実行した Notebook は削除(762314 の記述) | 1、11-08 |
| 12 | `ishankarnick/casmi26-vt0` | Ishan Karnick | `casmi26-v2-pool` の 710,701 構造に、公開パイプラインの `derive.py` の 45 変換を1段かけた 4,770 万構造。「プールだけから作ったので NIST は含まない」と記載 | CC BY-NC-SA 4.0 | `ishankarnick/casmi26-vt-training-code`(MIT、12-01 公開) | 1、11-10 |
| 13 | `ishankarnick/casmi26-vtlp` | Ishan Karnick | プール自身で leave-one-out 学習した、VT の各行が実在構造である見込み | CC BY-NC-SA 4.0 | 同上 | 2、11-10 |
| 14 | `ishankarnick/casmi26-vtpid` | Ishan Karnick | VT の各行の親(プールの pid) | CC BY-NC-SA 4.0 | 同上(`export_pid.py`) | 1、11-27 |
| 15 | `ahmedberatozer/casmi26-glacier` | Ahmed Berat Özer | ms-pred の GLACIER(MassSpecGym のチェックポイント、MIT)と実行ラッパー | Other | 推論コードとラッパーのみ。チェックポイントは ms-pred のもの | 1、09-28 |
| 16 | `ahmedberatozer/casmi26-iceberg` | Ahmed Berat Özer | ICEBERG 2.1(ms-pred、MassSpecGym msg_all のチェックポイント)と実行ラッパー、オフライン用 wheel | Other | 同上 | 1、09-26 |
| 17 | `sanpier/catalogue-experiment-saner` | sanpier | 説明なし。中身は `catalogue_experiment/`(`combiner_*.pkl`、`learned.py`、`ranking.py`、点数の表)と `catalogue_replay_checkpoint/`(panel の `test.parquet`、`identity_map.json` など)の計47ファイル | Unknown | `learned.py` などはあるが、何をどう作ったかの説明はない | 1、10-24 |
| 18 | `metric/rdkit-2026-3-3-wheel` | metric(Kaggle の指標用アカウント) | RDKit 2026.03.3 の wheel 4つ | Unknown | —(公式の wheel) | 1、09-08 |
| K | `popwenman/casmi26-scorer-train-v80`(Notebook) | popwenman | ソースが学習スクリプトそのもの。冒頭に「bgunshui の `casmi26-scorer-train-public`(11/01、削除済み)のレシピ=Saner の公開キット(#2、Apache-2.0)の設定のまま、epochs を 16 → 80 に変えたもの」。入力は #2、#18、競技データだけ | Notebook(ライセンス欄は API で取れず) | ソース全体が学習コード | v1、最終実行 12-01 |
| E | pub0525 に埋め込まれた V66AG の Output: `analog_core.py`、`analog_fpnet.py`、`analog_gen.py`、`frag_rescore.py`、`analog_ranker3.txt` | José Pedro Solano(V66AG)。`frag_rescore.py` は Huseyin Emre Aksoy 由来(Apache-2.0、0.465 パイプラインの帰属表) | V66AG のコメントに、ランカーは「held-out library molecules で学習」とだけある。`analog_core.py` の冒頭は、オフラインの道具 `analog_eval` / `analog_rank` と共有するとあるが、その道具は公開されていない | 原典の Notebook は Apache 2.0(PR #59 の README) | **ランカーの学習コードは見つからない。** 作者の公開 Dataset は API で0件。`frag_rescore.py` は冒頭に「Untrained」と書かれた規則ベース | — |

補足 [頁]: #2、#10、#11 の `final_model.pt` はどれも 11,872,818 バイトで、同じ構造のモデルと見られる(#11 の説明も同じ学習コードと書く)。

## 表2: どこで使うか [コ]、コミュニティの分類 [分]、規則に照らした見立て [推]

候補の列: b0 = baseline-v0、365 = exp365-icegl、525 = pub0525-nlc。段階の番号は `public-pipeline-0512.md` の表に合わせた。

| # | 入力 | 使う段階 [コ] | 候補 | 分類 [分] | 見立て [推] |
|---:|---|---|---|---|---|
| 1 | massbankharmonized | 段階7 ExtLib の上書き(セル26 が `spectra.parquet` を読む) | b0 365 525 | 低〜中(ビルドのスクリプトが同梱されていない) | 出典は許可データ。手順は文章だけなので、監査では自前の再構築コードが要るかもしれない |
| 2 | casmi-spectrum-model-v1 | 段階2〜5 の Dual neural の主モデル(`MODEL_PINS` で `final_model.pt` のハッシュを固定)。#K の学習キット | b0 365 525 | **高**(同梱の重みをそのまま使う場合。作者が「元の学習の再現は検証できない」と書いたため) | 学習コードはある。重みが「妥当な差」で再現できるかは未確認。#K と同じ手順で v1 の設定を回せば判定できる |
| 3 | extlib-gnps-full | 段階7 ExtLib の上書き(`ext_meta.parquet` など) | b0 365 525 | 低(ホストが GNPS-NIST14-MATCHES の 117 行を認めたと参加者が書く。760376、763616。自分では未読) | 来歴は行単位で追える |
| 4 | fold-safe-fpnet | 段階1 の PubChem 経路(0.465 パイプライン)、VT(`fpnet_fold0.pt`)、525 の類似体チャネル | b0 365 525 | 低 | 学習コードと分割コードを同梱 |
| 5 | fr3to25-clean | 段階7 FR 3-25(セル30) | b0 365 525 | **中**(学習スクリプトがハッシュで照合する派生入力3つが公開されていない。746430、761025) | 学習コードはある。足りない3入力を作り直せれば解消しそう |
| 6 | natural-product-knowledge-table | 段階1 の Engine 1 参照ライブラリ(`external_reference_spectra/`、0.465 パイプラインのセル36)、段階8 の NPX・NPF・E180X(`natural_products.parquet`、セル36・38・39)。VT の `lotus_structure_genus.parquet` は、設定に `TAX` がないので読まれない | b0 365 525 | **高**(`external_reference_spectra/` の生成スクリプトがない。764288、753900) | 本体の表は `build_np.py` で作り直せる。外部スペクトルの部分だけ生成コードがない。外部スペクトル自体は許可データ(MassBank・MoNA・GNPS) |
| 7 | natural-product-panel-benchmark | 0.465 パイプラインの EDA の表(セル16)だけ | b0 365 525 | 低 | 提出には効かない |
| 8 | pubchem-popularity-prior | 段階1 の PubChem 経路と文献数の事前分布、段階5・6 の DocPrior(`pool_popularity.csv`)、525 の式の合意の重ね(`pubchemlite_annotations.parquet`、`pool_lsid.npy`) | b0 365 525 | **中**(`pc_*` の配列が `casmi26-pubchem-tier` に行で合わせてあり、tier の生成スクリプトがない。764288) | 自身のビルドスクリプトはある。上流の tier(PubChem の公開データを質量で並べたもの)は、作り直しやすい部類 |
| 9 | attributed-v4g-reproduction-assets | **段階1 の全体**(0.465 パイプラインの Engine 1・2、PubChem 経路、ICE+GL、DreaMS の構造による空き埋め)、段階7 の P5 tail(0.465 パイプラインの Engine 1 が書き出したリストを使う)、段階8 の UNIQ(`casmi26-v3-models` のエンジンとランカー)、VT(`casmi26-v3-models` の FPNet A+B、`pool_meta.parquet`)、525 の類似体チャネル(`casmi26-v2-pool/fp_bits.npy`、`casmi26-v3-models` の FPNet)、525 の式の合意の重ね(`casmi26-v2-pool`、`casmi26-v4b-models/code/casmi/chem.py`) | b0 365 525 | **高**(第三者のチェックポイントと中間表を束ねていて、上流の来歴が不完全。764288、753662、753900、754292) | 使うのは一部のフォルダだけなので、761460 によれば使わないフォルダ(自前の `casmi26-spec2mol/` など)は問題にならない。問題は使うフォルダの上流(表3) |
| 10 | scorer-v2-model | VT の神経スコア(重み 0.125)。段階2〜5 の Dual neural の副モデルの候補(#K があれば #K が優先される並び) | b0 365 525 | **高**(ライセンス不明、説明なし、学習 Notebook が削除) | 学習の手順は #K と同じキットと推定できるが、この重みを作った実行は確認できない |
| 11 | casmi-scorer-x1full | VT の神経スコア(重み 0.375) | b0 365 525 | **中**(実行した Notebook が削除) | キット+設定+`train.parquet` で作り直せそう。ホストの「妥当な差」次第 |
| 12〜14 | vt0 / vtlp / vtpid | 最終段の仮想天然物の層(VT) | b0 365 525 | 緩和済み(12/01 に生成コードが公開。残るのは上流の `casmi26-v2-pool` と `derive.py` など) | 上流のプールが束ね(#9)の問題を引き継ぐ |
| 15〜16 | glacier / iceberg | 365・525 の最終セル ICE+GL。b0 でも 0.465 パイプラインの中で、#9 に入ったコピーが使われる | 365 525(直接) | 分類なし(764460 の対象は17個で、この2つを含まない) | ms-pred の公開チェックポイント(MassSpecGym)。MassSpecGym の構成に NIST が入らないかは、ここでは確かめていない |
| 17 | catalogue-experiment-saner | **読む箇所が見つからなかった。** `combiner`、`learned.py`、`catalogue` などで検索して該当なし。`**/test.parquet` を探すセルは、競技データのパス(`mass-spectra` を含む)を優先して並べるので、この Dataset の `panel/test.parquet` は選ばれない | b0 365 525 | **高**(ライセンス不明、説明なし、生成コードなし) | 使っていなければ 761460 により再現は不要。外しても出力は変わらないはずだが、実行して確かめてはいない |
| 18 | rdkit-2026-3-3-wheel | 指標と同じ InChIKey の計算(全段) | b0 365 525 | 低 | 公式の wheel |
| K | scorer-train-v80(Notebook の出力) | 段階2〜5 の Dual neural の副モデル(セル14)。VT の神経スコアのうち `OURS_BUNDLE`(重み 0.15) | b0 365 525 | **高**。ただし分類が挙げたのは `godgod3/casmi26-scorer-train-v80-1` で、こちらの `popwenman/casmi26-scorer-train-v80` とは別 | こちらの v80 は、ソースがそのまま学習コードで、入力は #2・#18・競技データだけ(事実)。再現性は #2 のキットの再現性に帰着する |
| E | V66AG の埋め込み(コード4本と `analog_ranker3.txt`) | 525 の類似体チャネル(`ANALOG_MODE='dump'`)と、VT × 類似体の合意(セル35) | 525 | 分類なし(Notebook の中にあり、Dataset ではないため) | **ランカーの重みに学習コードがない。** 745072・756893 の基準では、このままでは再現可能と言えない |

## 表3: 束ね Dataset(#9)のうち、0.465 パイプラインが使うフォルダの上流

`ROLE` の表(0.465 パイプラインのセル9)に載るフォルダ。上流の状態は [頁] で読んだもの、不明点は Discussion の記述 [分]。

| フォルダ(元の Dataset) | 役割 | 上流の学習・生成コード |
|---|---|---|
| `casmi26-v4b-models`、`casmi26-v3-models`、`casmi26-fpnet-full1`(Özer) | Engine 1(FPNet、LightGBM ランカー、特徴モデル)、PubChem 経路の FPNet A+B | [頁] `ahmedberatozer/casmi26-training-code`(10-19)が、各ファイルの学習スクリプト・引数・ログを対応づける。学習データは `train.parquet`・COCONUT・DreaMS 公式チェックポイント。[分] 作者自身が、FPNet B と full1 の種、いくつかのコマンドが記録されていないなどの欠けを書いている(762314)。[ホ] 1か月前の時点で full1 は「元の学習コードなしでは不可」 |
| `casmi26-v2-pool`(Özer) | 710,701 構造の候補プール | [頁] `train.parquet` と COCONUT だけから作ったと記載。生成スクリプトは今回確かめていない |
| PubChem tier(`pubchem_tier__pc_*.npy`、元は `casmi26-pubchem-tier`) | PubChem 経路の 1.06 億構造 | [頁] PubChem の CID-SMILES と CID-Mass から作ったと記載。[分] 生成スクリプトがない(764288) |
| `casmi26-fp-models-v2`、`casmi26-ranker-features`(prvsiyan) | Engine 2 の指紋モデルとランカーの学習行 | [頁] 元の学習スクリプトを同梱。「入力の版と書き出しの過程は不明」と作者が書く。[ホ] ranker-features は1か月前の時点で「元の学習コードなしでは不可」。[分] その後ビルダーが公開されたが一部が未検証(762314 Q2・Q3) |
| `casmi26-simulated-ranker-rows`(megayak) | Engine 2 のランカーの学習行 | [分] 生成コードがない(756893、764288)。[ホ] 自前のコードで作り直すのはよい |
| `coconut-casmi26-candidates`、`chebi-lipidmaps-casmi26`、`casmi-chebi-lmsd-structures`(sergiomalv、CC BY 4.0)、`casmi26-pubchemlite-cc0-candidate-fingerprints`(franciscoangulo、CC0) | Engine 2 の候補 | [分] 出典は許可データだが、作ったスクリプトは残っていない(762314 Q5) |
| `casmi26-iceberg`、`casmi26-glacier` | 0.465 パイプライン内の ICE+GL | #15・#16 と同じ |
| `hengck23-dreams-enveda-casmi26`(MIT) | 空いた順位を埋める構造 | 今回は確かめていない |
| `rdkit-2026-3-3-wheel`、`rdkit-wheels` | RDKit | — |

## 「来歴が検証できる入力だけ」にすると何を失うか(見積もり)

LB の寄与は、公開 Notebook が段階ごとに書いた Public LB の推移(`public-pipeline-0512.md`、#58 の README、764460 の投稿)。Public は約130分子で、1分子が 0.004〜0.008 にあたる。各段階は複数の入力を使うので、**入力1つあたりの寄与は分けられない**。

| 外す入力 | 失う段階 [コ] | 公開側が主張する寄与 |
|---|---|---|
| #17 catalogue-experiment-saner | なし(読む箇所が見つからない) | 0 [推]。実行して確かめてはいない |
| #10 scorer-v2-model | VT の神経スコアの一部(0.125)。Dual neural の予備 | 個別の主張なし。確かめられない |
| #2 spectrum-model-v1 と #K v80 | 段階2〜5 の Dual neural。VT の `OURS_BUNDLE`(0.15) | 段階2〜5 全体で 0.465 → 0.480(+0.015)。RRF・結合開裂の物理チェック・質量の事前分布を含むので、Dual neural だけの寄与は分からない |
| #6 knowledge-table | 段階1 の Engine 1 参照ライブラリの追加分、段階8 の NPX・NPF・E180X | 段階8 全体で 0.500 → 0.505(+0.005、APRIOR・UNIQ を含む)。段階1 への寄与は分けられない |
| #9 attributed-v4g | 段階1 の全体と、それに依存する後段すべて | **土台。外すと Notebook が動かない**(0.465 のすべて) |
| (中)#11 x1full | VT の神経スコアの主(0.375) | VT 全体で 0.505 → 0.512(+0.007) |
| (中)#5 fr3to25-clean | 段階7 の FR 3-25 | 段階7 全体で 0.495 → 0.500(+0.005、ExtLib・P5 tail を含む) |
| (中)#8 popularity-prior | 段階1 の PubChem 経路、段階5・6 の DocPrior、525 の式の合意の重ね | 段階1・6 には分けられない。式の合意の重ね+ICE+GL で 0.517 → 0.520(+0.003、764460) |
| (分類なし)E V66AG の埋め込み | 525 の類似体チャネルと VT × 類似体の合意 | 0.512 → 0.517(+0.005)。dennis6886 の Notebook は、手元の 413 分子で +0.0058 と書く |

ここから言えること [推]:

1. **高リスクの5個と v80 を外すと、今の3候補はどれも動かない。** 束ね(#9)が候補プールとエンジンを持っているため。残る入力(#1、#3、#4、#7、#12〜16、#18)だけでは、候補を作る段がない。VT(#12)もプールから作った誘導体で、プール自体は #9 にある。
2. **束ねを上流の原本(Özer の各 Dataset)に差し替えても、Engine 2 の上流(prvsiyan、megayak)と PubChem tier が、参加者の分類で同じく問題とされている。** 差し替えだけでは「検証できる入力だけ」にならない。Engine 2 と PubChem 経路を外すと、0.465 パイプラインのコードを書き換えることになり、LB は誰も測っていない。
3. **「検証できる入力だけ」の LB は、確かめられない。** こちらには、許可データだけで自作したパイプラインの LB がない。参加者の主張(764288)では、これらの Dataset とそれに乗った公開スタックは、許可データだけで作り直したパイプラインより最大で約 20% 高い。字面どおりなら 0.512 は 0.43 前後になるが [推]、根拠は示されていない。764460 のコメントには「0.45 より上は疑え」という参加者の意見もある。
4. **中間の案(実行1回で作れるもの)の価値は小さい。** たとえば #17 と #10 だけを外す案は、点はほぼ変わらない見込みだが [推]、高リスクのうち束ね(#9)・知識表(#6)・spectrum-model-v1(#2)は残る。保険としてはほとんど効かない。
5. **ホストの基準は「使うものを、コードと許可データで妥当な差で再現できるか」**(756893、761460)。ライセンスや NIST の問題ではなく、再現性の書類が揃うかの問題になっている。束ね(#9)の上流は、Özer の学習コードの公開(10-19)で前進したが、Engine 2 の学習行と PubChem tier に穴が残る。ホストが「妥当な差」をどこまで広く取るかで、結論が大きく変わる。
6. 手元の CV(`cv_data`)も #9 と #6 に依存している(#14 の 12/04 のコメント)。検証できる入力だけの路線にすると、手元の評価の土台も作り直しになる。

## 確かめられなかったこと・飛ばしたこと

- `bgunshui/casmi26-scorer-v2-model` の `README.md` は、ページのプレビューが読み込まれず読めなかった(サインインなし。ダウンロードはしていない)。
- Kaggle の Notebook 一覧 API(`/api/v1/kernels/list`)はサインインが要り(401)、V66AG の作者が学習用の Notebook を公開しているかは確かめていない。作者の公開 Dataset は API で0件だった。
- 参加者が引用するホストの回答(746430、750612、753662、760328、760376、763616)と、Dataset の Discussion(761025、#2 の Discussion)は読んでいない。表2 の分類の根拠のうち、これらに依るものは参加者の記述のまま。
- `casmi26-v2-pool`、PubChem tier、DreaMS の構造リストの生成スクリプトの有無は、今回のページの範囲では確かめていない。
- #17 を外しても出力が変わらないこと、#10 を外したときの点の動きは、実行していないので分からない。
- glacier / iceberg のチェックポイント(MassSpecGym)の学習データの構成は確かめていない。

## 出典

- Dataset のページ(表1の各行)、`https://www.kaggle.com/datasets/<owner>/<slug>`
- Notebook: [popwenman/casmi26-scorer-train-v80](https://www.kaggle.com/code/popwenman/casmi26-scorer-train-v80)、[josepedrosolano/casmi26-v66ag](https://www.kaggle.com/code/josepedrosolano/casmi26-v66ag)、[dennis6886/casmi26-parent-spectrum-reranking](https://www.kaggle.com/code/dennis6886/casmi26-parent-spectrum-reranking)、[panyizhouhahaha/casmi26-pub0525-nlc](https://www.kaggle.com/code/panyizhouhahaha/casmi26-pub0525-nlc)
- Discussion: 745072、750330、756893、761460(ホストの回答あり)、762314、764288(未回答)、764460(参加者の分類)
- リポジトリ: `competition/kaggle/baseline-v0/`、PR #32 の `competition/kaggle/exp365-icegl/`、PR #59 の `competition/kaggle/pub0525-nlc/`、`wiki/Research/public-pipeline-0512.md`
