"""web_quality — FineWeb-Edu v1.1: keep int_score >= 3, length gate via the shipped token_count
column (250-25,000 tokens ~= 1k-100k chars; blind-buildable, no text read), URL decon +
cross-source URL dedup applied via the decon hash set before this predicate."""

PROJECT_COLUMNS = ["int_score", "score", "token_count", "url", "language_score"]
CFG = {
    "policy_id": "web_quality",
    "min_int_score": 3,
    "min_tokens": 250,       # ~1,000 chars
    "max_tokens": 25000,     # ~100,000 chars
    "min_language_score": 0.6,
}


def apply(row, cfg):
    score = int(row.get("int_score") or 0)
    toks = row.get("token_count") or 0
    keep = (score >= cfg["min_int_score"]
            and cfg["min_tokens"] <= toks <= cfg["max_tokens"]
            and (row.get("language_score") or 1.0) >= cfg["min_language_score"])
    return keep, min(score * 51, 255), 10
