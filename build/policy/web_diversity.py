"""web_diversity — DCLM fasttext gate (P9-quantile thresholds) + fineweb-2 tiers (P13 measured
language sets; tier-1b universal gates) + finewiki propella/native fallback."""

PROJECT_COLUMNS = ["fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob", "url",
                   "language", "language_score", "minhash_cluster_size"]
CFG = {
    "policy_id": "web_diversity",
    "dclm_L1": 0.022, "dclm_L2": 0.019, "dclm_L3": 0.017,   # P9 overrides to measured quantiles
    "dclm_lo": 0.010, "dclm_hi": 0.95,
    "fw2_quality_min": "good", "fw2_edu_min": "moderate",
    "universal_glotlid_min": 0.95, "universal_max_char_dup": 0.3,
    "tier1b_cap_b": 30,
}


def _quant(x, lo, hi):
    import math
    x = max(min(float(x), hi), lo)
    return int(round(255 * math.log(x / lo) / math.log(hi / lo)))


def apply(row, cfg):
    src = row.get("__source_kind", "dclm")
    if src == "dclm":
        p = row.get("fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob")
        if p is None or float(p) < cfg["dclm_L3"]:
            return False, 0, 10
        return True, _quant(p, cfg["dclm_lo"], cfg["dclm_hi"]), 10
    if src == "finewiki":
        if (row.get("propella_quality") or "") >= cfg["fw2_quality_min"]:
            return True, _quant(0.5, cfg["dclm_lo"], cfg["dclm_hi"]), 12
        return True, 0, 10                     # native-metadata fallback, weight 1.0
    # fineweb-2: per-language gates from the REAL FineWeb-2 repo configs
    # (build/lang_table.json; 1,929 GlotLID codes, extracted 2026-12-28).
    # v4.4 native substitution: propella per-document classes are a 5.9B-row
    # dataset (per-row join impossible in-build) -> tier gates run on the
    # shipped language_score column against each language's own tuned
    # threshold (__lid_min, injected by emit from lang_table.json).
    tier = row.get("__fw2_tier")
    q, e = row.get("propella_quality"), row.get("propella_edu")
    lid_min = row.get("__lid_min", 0.3)
    ls = row.get("language_score") or 0.0
    if tier == "1":
        if q is not None and e is not None:
            if (q or "") >= cfg["fw2_quality_min"] and (e or "") >= cfg["fw2_edu_min"]:
                return True, _quant(0.5, cfg["dclm_lo"], cfg["dclm_hi"]), row.get("__rehydrate_w", 10)
            return False, 0, 10
        ok = ls >= lid_min
        return ok, _quant(0.5, cfg["dclm_lo"], cfg["dclm_hi"]) if ok else 0, \
            row.get("__rehydrate_w", 10)
    if tier in ("1b", "2"):
        ok = ls >= lid_min          # the language's own real tuned LID threshold
        return ok, _quant(0.5, cfg["dclm_lo"], cfg["dclm_hi"]) if ok else 0, 10
    return False, 0, 10


# FineWiki shards carry no propella columns (run #15 pass-1 chunk came out column-less):
# every row takes the native-metadata fallback -> keep all, unscored, weight 1.0.
CONSTANT_KINDS = {"finewiki": (True, 0, 10)}

COLUMN_TYPES = {"fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob": "float64",
                "url": "string", "language": "string", "language_score": "float64",
                "minhash_cluster_size": "int64",
                "propella_quality": "string", "propella_edu": "string"}


def _quant_np(x, lo, hi):
    """Vectorized _quant: identical expression order so the doubles agree bit for bit."""
    import numpy as np
    x = np.clip(np.asarray(x, dtype=np.float64), lo, hi)      # max(min(x, hi), lo)
    return np.round(255 * np.log(x / lo) / np.log(hi / lo)).astype(np.int64)   # round-half-even, like round()


def _str_col(tbl, name, default):
    """String column -> object ndarray with nulls replaced by `default`."""
    import numpy as np
    import pyarrow.compute as pc
    return np.asarray(pc.fill_null(tbl.column(name), default)).astype(object)


def apply_batch(tbl, cfg):
    """Vectorized twin of apply() over a pyarrow Table that emit.py already enriched
    (__source_kind, __fw2_tier, __lid_min, __rehydrate_w columns present; absent
    PROJECT_COLUMNS arrive as typed nulls). Same branch semantics per source kind;
    verified row by row against apply() by build/scripts/test_policy_vector.py."""
    import numpy as np
    import pyarrow.compute as pc

    kind = _str_col(tbl, "__source_kind", "dclm")
    is_dclm, is_wiki = kind == "dclm", kind == "finewiki"
    q05 = _quant_np(np.array([0.5]), cfg["dclm_lo"], cfg["dclm_hi"])[0]

    # --- dclm: fasttext gate
    p_col = tbl.column("fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob")
    p = np.asarray(pc.fill_null(p_col, -1.0)).astype(np.float64)
    p_ok = np.asarray(pc.is_valid(p_col)).astype(bool) & (p >= cfg["dclm_L3"])
    keep_d, score_d, w_d = p_ok, np.where(p_ok, _quant_np(p, cfg["dclm_lo"], cfg["dclm_hi"]), 0), 10

    # --- finewiki: propella >= good, else native fallback
    good = _str_col(tbl, "propella_quality", "") >= "good"
    keep_w, score_w = True, np.where(good, q05, 0)
    w_w = np.where(good, 12, 10)

    # --- fineweb-2: per-language tier gates on language_score vs the language's lid_min
    tier = _str_col(tbl, "__fw2_tier", "")
    ls = np.asarray(pc.fill_null(tbl.column("language_score"), 0.0)).astype(np.float64)
    lid_min = np.asarray(pc.fill_null(tbl.column("__lid_min"), 0.3)).astype(np.float64)
    ok = ls >= lid_min
    qv = _str_col(tbl, "propella_quality", "")
    ev = _str_col(tbl, "propella_edu", "")
    has_qe = np.asarray(pc.is_valid(tbl.column("propella_quality"))).astype(bool) & \
        np.asarray(pc.is_valid(tbl.column("propella_edu"))).astype(bool)
    good_qe = has_qe & (qv >= cfg["fw2_quality_min"]) & (ev >= cfg["fw2_edu_min"])
    rehy = np.asarray(pc.fill_null(tbl.column("__rehydrate_w"), 10)).astype(np.int64)
    t1 = tier == "1"
    t1b = (tier == "1b") | (tier == "2")
    keep_f = np.where(t1, np.where(has_qe, good_qe, ok), np.where(t1b, ok, False))
    score_f = np.where(t1, np.where(has_qe, np.where(good_qe, q05, 0), np.where(ok, q05, 0)),
                       np.where(t1b, np.where(ok, q05, 0), 0))
    w_f = np.where(t1, rehy, 10)

    keep = np.where(is_dclm, keep_d, np.where(is_wiki, keep_w, keep_f)).astype(bool)
    scores = np.where(is_dclm, score_d, np.where(is_wiki, score_w, score_f)).astype(np.uint8)
    weights = np.where(is_dclm, w_d, np.where(is_wiki, w_w, w_f)).astype(np.uint8)
    return keep, scores, weights
