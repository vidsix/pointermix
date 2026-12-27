"""fixture_code — minimal living example (used by scripts/fixture_test.py): pop-gates + stars
rank key + tier weights, mirroring the stack-v3 logic without nested structs."""

PROJECT_COLUMNS = ["stars", "is_fork", "num_files", "license_type"]
CFG = {
    "policy_id": "fixture_code", "min_files": 3, "allowlist": {"mit", "apache-2.0"},
    "stars_L3": 5, "stars_L2": 25, "stars_L1": 200, "w_mid": 13, "w_hi": 16,
}


def apply(row, cfg):
    stars = int(row.get("stars") or 0)
    if bool(row.get("is_fork")) or int(row.get("num_files") or 0) < cfg["min_files"]:
        return False, 0, 10
    lic = set(row.get("license_type") or [])
    if lic and not (lic & cfg["allowlist"]):
        return False, 0, 10
    if stars < cfg["stars_L3"]:
        return False, 0, 10
    w = cfg["w_hi"] if stars >= cfg["stars_L1"] else (cfg["w_mid"] if stars >= cfg["stars_L2"] else 10)
    import math
    return True, min(255, int(round(42.5 * math.log10(stars + 1)))), w
