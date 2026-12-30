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


# Types emit.py uses to null-fill a column the pass-1 chunk does not carry.
COLUMN_TYPES = {"int_score": "int64", "score": "float64", "token_count": "int64",
                "url": "string", "language_score": "float64"}


def apply_batch(tbl, cfg):
    """Vectorized twin of apply() over a pyarrow Table (pass-2 streaming path).

    Bit-for-bit identical to apply(): missing columns arrive as typed null columns
    (emit.py null-fills), so `x or default` semantics become fill_null (+ the
    falsy-zero case of `language_score or 1.0`). Returns (keep bool ndarray,
    scores uint8 ndarray, weights uint8 ndarray). Verified against apply() row by
    row by build/scripts/test_policy_vector.py (CI preflight).
    """
    import numpy as np
    import pyarrow.compute as pc

    score = np.asarray(pc.fill_null(tbl.column("int_score"), 0)).astype(np.int64)
    toks = np.asarray(pc.fill_null(tbl.column("token_count"), 0)).astype(np.int64)
    ls = np.asarray(pc.fill_null(tbl.column("language_score"), 1.0)).astype(np.float64)
    ls = np.where(ls == 0.0, 1.0, ls)                 # python: 0.0 or 1.0 -> 1.0
    keep = ((score >= cfg["min_int_score"]) & (toks >= cfg["min_tokens"]) & (toks <= cfg["max_tokens"])
            & (ls >= cfg["min_language_score"]))
    scores = np.clip(np.minimum(score * 51, 255), 0, 255).astype(np.uint8)   # u8 contract: clip, never wrap
    return keep, scores, np.full(len(scores), 10, dtype=np.uint8)
