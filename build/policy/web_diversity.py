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
    # fineweb-2: tier sets injected by scan via __fw2_tier + propella classes
    tier = row.get("__fw2_tier")
    q, e = row.get("propella_quality"), row.get("propella_edu")
    if tier == "1":
        if (q or "") >= cfg["fw2_quality_min"] and (e or "") >= cfg["fw2_edu_min"]:
            return True, _quant(0.5, cfg["dclm_lo"], cfg["dclm_hi"]), row.get("__rehydrate_w", 10)
        return False, 0, 10
    if tier in ("1b", "2"):
        ok = ((row.get("glotlid_conf") or 0) >= cfg["universal_glotlid_min"]
              and (row.get("char_dup_ratio") or 0) <= cfg["universal_max_char_dup"]
              and (row.get("__n_chars") or 0) >= 200)
        return ok, _quant(0.5, cfg["dclm_lo"], cfg["dclm_hi"]) if ok else 0, 10
    return False, 0, 10
