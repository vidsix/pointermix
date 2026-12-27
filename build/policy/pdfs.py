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
