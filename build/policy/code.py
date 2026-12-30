"""code — Stack-Edu score anchor + Stack-v3 pop-gates (metadata only) + Nemotron-Code prefix.
v4.1: P12 fallback ladder + nemotron prefix backfill are recorded in build_log policy_overrides;
stars nulls -> 0 (P7)."""

PROJECT_COLUMNS = ["score", "github_metadata", "num_files", "language"]  # top-level names
CFG = {
    "policy_id": "code",
    "stack_edu_min_L3": 3.5, "stack_edu_anchor": 4.5, "stack_edu_weight_hi": 14,
    "stars_L3": 5, "stars_L2": 25, "stars_L1": 200,
    "stars_weight_mid": 13, "stars_weight_hi": 16,
    "max_repo_bytes": 10 * 1024 * 1024, "max_files": 10000, "min_files": 3,
    "license_allowlist": {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause"},
    "stars_lo": 0.0, "stars_hi": 1000000.0,
    "ladder": {"stars_L3": 5, "stars_L2": 25, "stars_L1": 200},   # P12 override point
}

# Whole-source constant outcomes (emit.py consumes only the sidecar for these; the
# per-row ladder below would return exactly this for every row of that source kind).
CONSTANT_KINDS = {"nemotron-code": (True, 0, 10)}   # documented row-order prefix source, unscored


SHAPE_COLUMNS = {"github_metadata", "num_files", "license_type", "is_vendor", "is_fork", "stars",
                "__repo_bytes"}      # repo-shape inputs: absent on stack-edu (per-file) rows


def apply_batch(tbl, cfg):
    """Vectorized twin for the stack-edu shape ONLY (score column, no repo-shape columns):
    keep if score >= stack_edu_min_L3; u8 = int(score*51); weight 14 if >= anchor else 10.
    Any other shape raises NotImplementedError and emit.py falls back to apply() per row.
    Verified against apply() by build/scripts/test_policy_vector.py."""
    import numpy as np
    import pyarrow.compute as pc
    # emit null-fills missing policy columns, so "present" means at least one valid value
    present = {c for c in tbl.column_names if c in SHAPE_COLUMNS
               and pc.any(pc.is_valid(tbl.column(c))).as_py()}
    if present or "score" not in tbl.column_names:
        raise NotImplementedError(f"code.apply_batch covers the stack-edu score-only shape only (has {sorted(present)})")
    col = tbl.column("score")
    sc = np.asarray(pc.fill_null(col, -1.0)).astype(np.float64)
    valid = np.asarray(pc.is_valid(col)).astype(bool)
    keep = valid & (sc >= cfg["stack_edu_min_L3"])
    scores = np.clip(np.minimum(np.trunc(sc * 51), 255), 0, 255).astype(np.uint8)
    weights = np.where(valid & (sc >= cfg["stack_edu_anchor"]), cfg["stack_edu_weight_hi"], 10).astype(np.uint8)
    return keep, scores, weights


def _stars_u8(stars, cfg):
    import math
    return min(255, int(round(42.5 * math.log10(int(stars or 0) + 1))))


def apply(row, cfg):
    if row.get("__source_kind") == "nemotron-code":
        return True, 0, 10            # documented row-order prefix source (unscored)
    repo_bytes = row.get("__repo_bytes", 0)
    n_files_raw = row.get("num_files")
    n_files = int(n_files_raw) if n_files_raw is not None else None
    has_files = n_files is not None   # stack-edu rows are per-file: no repo shape
    stars = int(row.get("github_metadata", {}).get("stars") or 0) if isinstance(row.get("github_metadata"), dict) else int(row.get("stars") or 0)
    is_fork = bool(row.get("github_metadata", {}).get("is_fork") if isinstance(row.get("github_metadata"), dict) else row.get("is_fork"))
    lic = set(row.get("license_type") or [])
    if is_fork or row.get("is_vendor") or (has_files and (n_files < cfg["min_files"] or n_files > cfg["max_files"])):
        return False, 0, 10
    if repo_bytes > cfg["max_repo_bytes"] or (lic and not (lic & cfg["license_allowlist"])):
        return False, 0, 10
    sc = row.get("score")
    if sc is not None:                                   # stack-edu float score anchor
        if float(sc) < cfg["stack_edu_min_L3"]:         # (no github_metadata on these rows)
            return False, 0, 10
        return True, min(int(float(sc) * 51), 255), cfg["stack_edu_weight_hi"] if float(sc) >= cfg["stack_edu_anchor"] else 10
    if stars < cfg["ladder"]["stars_L3"]:                # stack-v3: pop ladder on stars
        return False, 0, 10
    w = cfg["stars_weight_hi"] if stars >= cfg["ladder"]["stars_L1"] else (
        cfg["stars_weight_mid"] if stars >= cfg["ladder"]["stars_L2"] else 10)
    return True, _stars_u8(stars, cfg), w                # stack-v3: rank by stars
