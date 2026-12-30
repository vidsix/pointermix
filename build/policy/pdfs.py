"""pdfs — finepdfs-edu as-released (no re-filter) + finepdfs gap-fill tiers (L3 only):
T1 propella-annotated langs quality>=good & edu>=moderate; T2 fw_edu_scores>=2.5;
T3 uniform 25%/lang cap; EN <= 30% of gap-fill."""

PROJECT_COLUMNS = ["fw_edu_scores", "url", "language", "token_count"]
CFG = {
    "policy_id": "pdfs",
    "propella_quality_min": "good",          # ordinal class
    "propella_edu_min": "moderate",
    "tier2_min_fw_edu": 2.5,
    "tier3_sample_rate": 0.25,
    "en_gap_fill_cap": 0.30,
    "fw_edu_lo": 1.0, "fw_edu_hi": 5.0,      # log-quantize range for scores.u8
}


def _quant(x, lo, hi):
    import math
    x = max(min(float(x), hi), lo)
    return int(round(255 * math.log(x / lo) / math.log(hi / lo)))


def apply(row, cfg):
    lang = (row.get("language") or "").lower()
    edu = row.get("fw_edu_scores")
    propella = row.get("propella_quality"), row.get("propella_edu")
    if edu is not None and float(edu) >= 3.0:
        return True, _quant(edu, cfg["fw_edu_lo"], cfg["fw_edu_hi"]), 10      # Edu tier
    if all(propella) and propella[0] >= cfg["propella_quality_min"] and propella[1] >= cfg["propella_edu_min"]:
        return True, _quant(2.0, cfg["fw_edu_lo"], cfg["fw_edu_hi"]), 10      # gap-fill T1
    if edu is not None and float(edu) >= cfg["tier2_min_fw_edu"]:
        return True, _quant(edu, cfg["fw_edu_lo"], cfg["fw_edu_hi"]), 10      # gap-fill T2
    return (row.get("__tier3_sample") is True), 0, 10                          # gap-fill T3


# Column types emit.py uses to null-fill a column the pass-1 chunk does not carry.
COLUMN_TYPES = {"fw_edu_scores": "float64", "url": "string", "language": "string",
                "token_count": "int64", "propella_quality": "string", "propella_edu": "string"}


def _quant_np(x, lo, hi):
    """Vectorized _quant (same expression order -> same doubles; round-half-even)."""
    import numpy as np
    x = np.clip(np.asarray(x, dtype=np.float64), lo, hi)
    return np.round(255 * np.log(x / lo) / np.log(hi / lo)).astype(np.int64)


def apply_batch(tbl, cfg):
    """Vectorized twin of apply() over a table emit.py enriched (__edu_mean = document
    mean of the per-page fw_edu_scores list, __tier3_sample = deterministic 25 %/lang
    sample). Same tier order Edu -> T1 -> T2 -> T3; verified against apply() by
    build/scripts/test_policy_vector.py."""
    import numpy as np
    import pyarrow.compute as pc

    n = tbl.num_rows
    edu_col = tbl.column("__edu_mean")
    has_edu = np.asarray(pc.is_valid(edu_col)).astype(bool)
    edu = np.asarray(pc.fill_null(edu_col, 0.0)).astype(np.float64)
    t_edu = has_edu & (edu >= 3.0)                                   # Edu tier

    def _s(name):
        return np.asarray(pc.fill_null(tbl.column(name), "")).astype(object)
    pq_, pe_ = _s("propella_quality"), _s("propella_edu")
    has_p = np.fromiter((bool(a) and bool(b) for a, b in zip(pq_, pe_)), bool, n)   # all(propella)
    t1 = has_p & (pq_ >= cfg["propella_quality_min"]) & (pe_ >= cfg["propella_edu_min"])
    t2 = has_edu & (edu >= cfg["tier2_min_fw_edu"])
    t3 = np.asarray(pc.fill_null(tbl.column("__tier3_sample"), False)).astype(bool)

    keep = t_edu | t1 | t2 | t3
    q_edu, q_2 = _quant_np(edu, cfg["fw_edu_lo"], cfg["fw_edu_hi"]), \
        int(_quant_np(np.array([2.0]), cfg["fw_edu_lo"], cfg["fw_edu_hi"])[0])
    scores = np.where(t_edu, q_edu, np.where(t1, q_2, np.where(t2, q_edu, 0)))
    return keep, scores.astype(np.uint8), np.full(n, 10, dtype=np.uint8)
