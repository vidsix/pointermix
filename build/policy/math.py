"""math — FineMath/InfiWebMath quality anchor + OpenWebMath headroom filler
+ MegaMath-web flex filler. All sources ODC-BY 1.0 (2026-12-27 license-clean
ladder; Nemotron-CC-Math-v1 / Nemotron-Math-v2 removed on license grounds).
In-slice MinHash (CC-derived overlap) applied upstream in pass 1.

Kinds (assigned by the pass-1 plan per repo/config):
  finemath4 / infiwebmath4  : 4+ quality core, baked weight 1.2 (x10 -> 12)
  finemath3 / infiwebmath3  : 3-band pool, weight 1.0
  owm                       : open-web-math, weight 1.0, row-order prefix
  megamath                  : megamath-web shards, weight 1.0, flex filler
scores.u8 keeps the native int_score/score (levels rank on it); weights.u8
carries the band weight. Missing score columns fall back to the 3-band default.
"""

PROJECT_COLUMNS = ["int_score", "score", "config"]   # top-level names in pass-1 chunks
CFG = {
    "policy_id": "math",
    "anchor_w_4plus": 12,   # 1.2 x10 - finemath-4plus / infiwebmath-4plus bands
    "pool_w": 10,           # 1.0 x10 - 3-bands, OWM, megamath-web
}

# Whole-source constant outcomes emit.py consumes straight from the sidecar. MegaMath
# and OpenWebMath shards carry NONE of the projected score columns (run #15 pass-1
# chunks for them came out column-less), so every row takes the pool branch with the
# missing-score default (score None -> 3*51 = 153, weight 1.0). Verified == apply().
CONSTANT_KINDS = {"megamath": (True, 153, 10), "owm": (True, 153, 10)}


def apply(row, cfg):
    src = row.get("__source_kind", "finemath3")
    score = row.get("int_score") or row.get("score")
    if src in ("finemath4", "infiwebmath4"):
        try:
            s = min(int(float(score or 5) * 51), 255)
        except (TypeError, ValueError):
            s = 255
        return True, max(s, 204), cfg["anchor_w_4plus"]
    if src in ("finemath3", "infiwebmath3", "owm", "megamath"):
        try:
            s = min(max(int(float(score or 3) * 51), 1), 255)
        except (TypeError, ValueError):
            s = 3 * 51
        return True, s, cfg["pool_w"]
    return False, 0, 10
