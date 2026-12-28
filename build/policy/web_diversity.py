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
