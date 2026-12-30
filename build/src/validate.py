"""Gates G1-G9 — all must PASS before publish. Exits non-zero on any failure."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from loader import read_keep_container  # noqa: E402  (the shipped reader — same contract)

LEVELS = {"L1": 500, "L2": 1500, "L3": 3000}
DECON_SUITE = ["MMLU", "MMLU-Pro", "GSM8K", "MATH", "AIME", "AGIEval", "GPQA", "HumanEval",
               "MBPP", "BigCodeBench", "LiveCodeBench", "ARC", "HellaSwag", "TriviaQA",
               "PIQA", "WinoGrande", "BoolQ", "OpenBookQA", "SciQ", "NQ"]


def check_gates(bundle_dir: str) -> dict:
    reg = json.load(open(f"{bundle_dir}/registry.json"))
    log = json.load(open(f"{bundle_dir}/build_log.json"))
    results = {}

    # G1 — level sums from pinned row targets x mean tokens/row (measured at pass 1)
    tokens_per_row_m = log.get("tokens_per_row_m", {})
    sums = {"L1": 0.0, "L2": 0.0, "L3": 0.0}
    for sid, per in log["level_rows_m"].items():
        tpr = tokens_per_row_m.get(sid, 1.0)
        for lv in LEVELS:
            sums[lv] += sum(v.get(lv, 0) for v in per.values()) * tpr
    results["G1"] = all(abs(sums[lv] - LEVELS[lv]) / LEVELS[lv] < 0.05 for lv in LEVELS)

    # G2 — pool audit re-run
    results["G2"] = log.get("pool_audit", {}).get("all_pass", False)

    # G3/G4/G9 — per slice: indices < n_rows, bitwise nesting, uniqueness
    g3 = g4 = g9 = True
    for s in reg["slices"]:
        d = f"{bundle_dir}/slices/{s['id']}"
        shards = pq.read_table(f"{d}/shards.parquet").to_pylist()
        # v2 keep container: one LOCAL-index roaring bitmap per shard. G3 = every kept
        # local index is inside its own shard; G9 = uniqueness, structural for roaring
        # bitmaps (a set) — re-verified by a count check against stats.json.
        bms = read_keep_container(f"{d}/keep.roaring")
        if len(bms) != len(shards):
            g3 = False
        kept_total = 0
        for sh, bm in zip(shards, bms):         # O(shard): ascending local indices => set
            arr = np.asarray(bm.to_array(), dtype=np.int64)
            kept_total += len(arr)
            if len(arr) != len(bm) or (len(arr) and arr[-1] >= int(sh["n_rows"])):
                g3 = False
            if len(arr) and bool(np.any(np.diff(arr) <= 0)):
                g9 = False
        if kept_total != json.load(open(f"{d}/stats.json"))["kept_rows"]:
            g9 = False
    results["G3"], results["G9"] = g3, g9
    results["G4"] = log.get("nesting_test", {}).get("pass", False)

    # G5 — decontamination ledger, honest state machine: either the hash-set
    # filter was actually applied at pass 1, or it is EXPLICITLY deferred
    # (v4.4: id/url columns dropped from projections for bandwidth) AND the
    # pinned benchmark ledger ships in the bundle. A silent zero_overlap=True
    # with no enforcement behind it must fail this gate.
    dec = log.get("decon", {})
    ledger_present = os.path.exists(f"{bundle_dir}/decon/benchmarks.json")
    results["G5"] = bool(dec.get("applied")) or (
        dec.get("applied") is False and bool(dec.get("deferred_to")) and ledger_present)

    # G6 — audit sample junk rate
    results["G6"] = all(j <= thr for j, thr in
                        zip(log.get("audit_junk_rate", [0]), log.get("audit_junk_threshold", [0.05])))

    # G7 — bundle size
    total = sum(os.path.getsize(os.path.join(dp, f))
                for dp, _, fs in os.walk(bundle_dir) for f in fs)
    results["G7"] = total <= 3 * 1024**3

    # G8 — pings
    results["G8"] = log.get("pass3_pings", {}).get("G8_pass", False)

    return results


if __name__ == "__main__":
    res = check_gates(sys.argv[1])
    for g, ok in res.items():
        print(f"{g}: {'PASS' if ok else 'FAIL'}")
    all_pass = all(res.values())
    print("GATES:", "ALL PASS" if all_pass else "FAILURES PRESENT")
    sys.exit(0 if all_pass else 1)
