"""Flash spectral entropy similarity, copied verbatim from the public CASMI26 pipeline.

Source: competition/kaggle/baseline-v0 (Kaggle notebook lineage, Apache 2.0). Kept identical so
that tuning results transfer to the pipeline (Issue #13). Do not "improve" this file.
"""

# ruff: noqa
import numpy as np


def compute_flash_spectral_entropy(mz, intensities, noise_threshold: float = 0.01) -> float:
    """Calculates Flash Spectral Entropy for an MS/MS spectrum according to Li et al. (Nature Methods 2021)."""
    if len(mz) == 0 or len(intensities) == 0:
        return 0.0
    intensities = np.asarray(intensities, dtype=np.float64)
    max_i = float(np.max(intensities))
    if max_i <= 0.0:
        return 0.0
    mask = intensities >= (noise_threshold * max_i)
    sub_int = intensities[mask]
    if len(sub_int) == 0:
        return 0.0
    total_i = float(np.sum(sub_int))
    p = sub_int / total_i
    p = p[p > 0.0]
    s = -float(np.sum(p * np.log(p)))
    if s < 3.0:
        weight = (1.0 + s) / 4.0
        w_int = sub_int**weight
        w_tot = float(np.sum(w_int))
        if w_tot > 0.0:
            p_w = w_int / w_tot
            p_w = p_w[p_w > 0.0]
            s = -float(np.sum(p_w * np.log(p_w)))
    return max(0.0, s)


def compute_entropy_similarity(mz_a, int_a, mz_b, int_b, tolerance_da: float = 0.01) -> float:
    """Calculates pairwise Flash Spectral Entropy similarity in [0, 1]."""
    mz_a, int_a = np.asarray(mz_a, dtype=np.float64), np.asarray(int_a, dtype=np.float64)
    mz_b, int_b = np.asarray(mz_b, dtype=np.float64), np.asarray(int_b, dtype=np.float64)
    if len(mz_a) == 0 and len(mz_b) == 0:
        return 1.0
    if len(mz_a) == 0 or len(mz_b) == 0:
        return 0.0
    max_a = float(np.max(int_a)) if len(int_a) > 0 else 0.0
    max_b = float(np.max(int_b)) if len(int_b) > 0 else 0.0
    if max_a <= 0.0 and max_b <= 0.0:
        return 1.0
    if max_a <= 0.0 or max_b <= 0.0:
        return 0.0
    mask_a, mask_b = int_a >= 0.01 * max_a, int_b >= 0.01 * max_b
    mza_f, inta_f = mz_a[mask_a], int_a[mask_a]
    mzb_f, intb_f = mz_b[mask_b], int_b[mask_b]
    if len(mza_f) == 0 and len(mzb_f) == 0:
        return 1.0
    if len(mza_f) == 0 or len(mzb_f) == 0:
        return 0.0
    idx_a, idx_b = np.argsort(mza_f), np.argsort(mzb_f)
    mza_s, inta_s = mza_f[idx_a], inta_f[idx_a]
    mzb_s, intb_s = mzb_f[idx_b], intb_f[idx_b]
    s_a = compute_flash_spectral_entropy(mza_s, inta_s)
    s_b = compute_flash_spectral_entropy(mzb_s, intb_s)
    merged_int = []
    i = j = matched = 0
    len_a, len_b = len(mza_s), len(mzb_s)
    while i < len_a and j < len_b:
        diff = mza_s[i] - mzb_s[j]
        if abs(diff) <= tolerance_da:
            merged_int.append(inta_s[i] + intb_s[j])
            matched += 1
            i += 1
            j += 1
        elif diff < 0:
            merged_int.append(inta_s[i])
            i += 1
        else:
            merged_int.append(intb_s[j])
            j += 1
    if matched == 0:
        return 0.0
    while i < len_a:
        merged_int.append(inta_s[i])
        i += 1
    while j < len_b:
        merged_int.append(intb_s[j])
        j += 1
    merged_arr = np.array(merged_int, dtype=np.float64)
    tot_ab = float(np.sum(merged_arr))
    if tot_ab <= 0.0:
        return 0.0
    p_ab = merged_arr / tot_ab
    p_ab = p_ab[p_ab > 0.0]
    s_ab = -float(np.sum(p_ab * np.log(p_ab)))
    if s_ab < 3.0:
        weight_ab = (1.0 + s_ab) / 4.0
        w_ab = merged_arr**weight_ab
        w_tot = float(np.sum(w_ab))
        if w_tot > 0.0:
            p_wab = w_ab / w_tot
            p_wab = p_wab[p_wab > 0.0]
            s_ab = -float(np.sum(p_wab * np.log(p_wab)))
    sim = 1.0 - (2.0 * s_ab - s_a - s_b) / np.log(4.0)
    return float(np.clip(sim, 0.0, 1.0))
