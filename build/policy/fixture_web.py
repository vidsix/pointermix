"""fixture_web — minimal living example of the policy contract (used by scripts/fixture_test.py):
keep int_score >= 3 with a token_count length gate (mirrors the real blind-buildable gate),
rank by int_score, weight 1.0."""

PROJECT_COLUMNS = ["int_score", "token_count", "url", "language_score"]
CFG = {"policy_id": "fixture_web", "min_int_score": 3, "min_tokens": 250, "max_tokens": 25000}


def apply(row, cfg):
    score = int(row.get("int_score") or 0)
    toks = int(row.get("token_count") or 0)
    keep = score >= cfg["min_int_score"] and cfg["min_tokens"] <= toks <= cfg["max_tokens"]
    return keep, min(score * 51, 255), 10
