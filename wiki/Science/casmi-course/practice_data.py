"""練習で使う公開スペクトルの抜粋と架空データ。出典は第1〜3回を参照。"""

PROTON_MASS = 1.007276
ADDUCT_SHIFTS = {"[M+H]+": PROTON_MASS, "[M+Na]+": 22.989218, "[M-H]-": -PROTON_MASS}
CAFFEINE_EXACT_MASS = 194.08038
CAFFEINE_QUERY_MZ = 195.0873
CAFFEINE_QUERY_PEAKS = [(138.06627, 447), (110.07127, 117)]
CAFFEINE_REFERENCE_MZ = 195.0877
# 比較で使うピークだけを抜粋。組は (m/z, 記録の相対強度)。
CAFFEINE_40V = [(42.0440, 433), (110.0718, 600), (123.0427, 544), (138.0657, 999)]
CAFFEINE_80V = [(41.0375, 74), (42.0444, 999), (53.0209, 888), (68.0420, 203)]

# 第5〜6回で共通の検証集合。キーは練習用のスペクトル ID、値は分子 ID。
VALIDATION_SPECTRA = {"A-2": "A", "B-2": "B", "C-1": "C", "D-1": "D", "E-1": "E"}

# A は第3回のカフェインに対応。B〜E の順位は練習用に設定した。
BASE_RANKS = {"A": 1, "B": None, "C": 31, "D": 12, "E": 4}
CASE_ADDUCTS = {"A": "[M+H]+", "B": "[M+Na]+", "C": "[M+H]+", "D": "[M-H]-", "E": "[M+H]+"}
