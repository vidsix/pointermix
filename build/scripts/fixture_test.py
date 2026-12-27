"""PointerMix fixture test — exercises the shipped emit + loader + export_flat code paths on a
synthetic micro-bundle BEFORE any real build. Mirrors gate G1 (sums), G4 (nesting, bitwise),
G9 (uniqueness), weight clamping (L1/L2 = 1.0, L3 = baked), score-ranked prefix cuts,
pointer->text rehydration, and the flat-export round trip.

Run:  python scripts/fixture_test.py     -> must print ALL PASS
"""

import json
import os
import pathlib
import random
import shutil
import sys

import pyarrow as pa
import pyarrow.parquet as pq

PKG = str(pathlib.Path(__file__).resolve().parents[2])
FIX = "/tmp/pointermix_fixture"
sys.path.insert(0, f"{PKG}/build/src")
sys.path.insert(0, f"{PKG}/build")          # policy.* import root
sys.path.insert(0, PKG)                      # loader.py

import emit  # noqa: E402
from loader import PointerMix, nesting_violations  # noqa: E402
import export_flat  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


def make_shard(path, n, rows_fn):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = [rows_fn(i) for i in range(n)]
    tbl = pa.table({k: [r[k] for r in rows] for k in rows[0]})
    pq.write_table(tbl, path, row_group_size=250)
    return rows


def main():
    shutil.rmtree(FIX, ignore_errors=True)
    os.makedirs(f"{FIX}/sources", exist_ok=True)
    rng = random.Random(42)

    # ---- synthetic sources (fixture repos; text column present but emit NEVER reads it)
    web_rows = []
    for shard in range(2):
        rows = make_shard(
            f"{FIX}/sources/fixture.web/shard{shard}.parquet", 1000,
            lambda i, s=shard: {"int_score": rng.randint(0, 5), "url": f"u{s}-{i}",
                                "language_score": 0.9, "token_count": rng.randint(50, 30000),
                                "text": f"WEB-TEXT s{s} r{i}"})
        web_rows += rows
    code_rows = make_shard(
        f"{FIX}/sources/fixture.code/repos.parquet", 600,
        lambda i: {"stars": rng.choice([0, 3, 7, 40, 300, 1500]), "is_fork": i % 7 == 0,
                   "num_files": rng.randint(1, 12), "license_type": ["mit"] if i % 2 else ["gpl"],
                   "text": f"CODE-TEXT r{i}"})
    synth_rows = make_shard(
        f"{FIX}/sources/fixture.synth/docs.parquet", 300,
        lambda i: {"category": rng.choice(["rqa", "textbooks", "sft"]), "uuid": f"u{i}",
                   "text": f"SYNTH-TEXT r{i}"})

    # ---- emit (pass 2 semantics) — note: emit reads only policy columns
    def shard_manifest(p, n):
        pf = pq.ParquetFile(p)
        return {"shard_path": os.path.relpath(p, f"{FIX}/sources"),
                "n_rows": n,
                "row_group_sizes": [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)],
                "bytes": os.path.getsize(p)}

    stats_web = emit.emit_slice("web_quality", [
        {"source": "fixture.web", "policy": "fixture_web", "source_root": f"{FIX}/sources",
         "shard_rows": [shard_manifest(f"{FIX}/sources/fixture.web/shard{s}.parquet", 1000) for s in range(2)]},
    ], f"{FIX}/bundle/slices/web_quality")
    stats_code = emit.emit_slice("code", [
        {"source": "fixture.code", "policy": "fixture_code", "source_root": f"{FIX}/sources",
         "shard_rows": [shard_manifest(f"{FIX}/sources/fixture.code/repos.parquet", 600)]},
    ], f"{FIX}/bundle/slices/code")
    stats_synth = emit.emit_slice("synth_reasoning", [
        {"source": "fixture.synth", "policy": "fixture_synth", "source_root": f"{FIX}/sources",
         "shard_rows": [shard_manifest(f"{FIX}/sources/fixture.synth/docs.parquet", 300)]},
    ], f"{FIX}/bundle/slices/synth_reasoning")

    # fixture registry + build_log (local source_base pin -> fsspec reads local files)
    registry = {
        "dataset": "PointerMix-fixture", "version": "fixture",
        "source_base": {"fixture.web": f"{FIX}/sources", "fixture.code": f"{FIX}/sources",
                        "fixture.synth": f"{FIX}/sources"},
        "slices": [
            {"id": "web_quality", "source": {"repo": "fixture.web"}},
            {"id": "code", "source": {"repo": "fixture.code"}},
            {"id": "synth_reasoning", "source": {"repo": "fixture.synth"}},
        ],
    }
    json.dump(registry, open(f"{FIX}/bundle/registry.json", "w"), indent=2)
    web_keep = sum(1 for r in web_rows if r["int_score"] >= 3 and 250 <= r["token_count"] <= 25000)
    code_keep = sum(1 for r in code_rows
                    if not r["is_fork"] and r["num_files"] >= 3 and r["license_type"] == ["mit"]
                    and r["stars"] >= 5)
    synth_keep = sum(1 for r in synth_rows if r["category"] in ("rqa", "textbooks"))
    build_log = {
        "text_columns": {"fixture.web": "text", "fixture.code": "text", "fixture.synth": "text"},
        "level_rows_m": {
            "web_quality": {"fixture.web": {"L1": 0.0003, "L2": 0.0006, "L3": web_keep / 1e6}},
            "code": {"fixture.code": {"L1": 0.0001, "L2": 0.0002, "L3": code_keep / 1e6}},
            "synth_reasoning": {"fixture.synth": {"L1": 0.0001, "L2": 0.0002, "L3": synth_keep / 1e6}},
        },
    }
    json.dump(build_log, open(f"{FIX}/bundle/build_log.json", "w"), indent=2)

    print("=== PointerMix fixture test ===")
    print(f"  pools: web {stats_web['pool_rows']} -> kept {stats_web['kept_rows']} | "
          f"code {stats_code['pool_rows']} -> {stats_code['kept_rows']} | "
          f"synth {stats_synth['pool_rows']} -> {stats_synth['kept_rows']}")

    pm = PointerMix(f"{FIX}/bundle")
    v1, v2, v3 = pm.realize("L1"), pm.realize("L2"), pm.realize("L3")

    # G1-style sums: per-source prefix cuts respected
    w_t = {lv: round(v * 1e6) for lv, v in build_log["level_rows_m"]["web_quality"]["fixture.web"].items()}
    check("web per-level counts == targets",
          [len(v1["web_quality"]), len(v2["web_quality"]), len(v3["web_quality"])]
          == [w_t["L1"], w_t["L2"], w_t["L3"]],
          f"{[len(v1['web_quality']), len(v2['web_quality']), len(v3['web_quality'])]} vs {[w_t['L1'], w_t['L2'], w_t['L3']]}")
    check("code per-level counts == targets (pool-capped)",
          [len(v1["code"]), len(v2["code"]), len(v3["code"])]
          == [100, min(200, code_keep), code_keep],
          f"{[len(v1['code']), len(v2['code']), len(v3['code'])]} vs [100, {min(200, code_keep)}, {code_keep}]")

    # G4 — bitwise nesting via pointer sets
    check("G4 nesting L1<=L2<=L3 (all slices)", nesting_violations(v1, v2) == [] and nesting_violations(v2, v3) == [])
    check("G9 within-level uniqueness", all(
        len({(p.source, p.row_idx) for p in v}) == len(v)
        for vv in (v1, v2, v3) for v in vv.values()))

    # score-ranked prefix property: L1 web rows all have >= score of any L2-only web row
    s1 = [p.score for p in v1["web_quality"]]
    s2_only = [p.score for p in v2["web_quality"] if p.row_idx not in {q.row_idx for q in v1["web_quality"]}]
    check("web L1 is the score-desc prefix", min(s1) >= max(s2_only) if s2_only else True,
          f"L1 scores {min(s1)}..{max(s1)}")

    # unscored prefix source: synth L1 must be the first rows by row_idx
    r1 = sorted(p.row_idx for p in v1["synth_reasoning"])
    r2 = sorted(p.row_idx for p in v2["synth_reasoning"])
    check("synth prefix order (row_idx)", r1 == sorted(r1) and set(r1) <= set(r2) and r1 == r2[:len(r1)])

    # weights: L1/L2 clamp to 1.0; L3 carries baked 1.6/1.3
    check("L1 weights all 1.0", all(p.weight == 1.0 for vv in v1.values() for p in vv))
    w3 = {p.weight for p in v3["code"]}
    check("L3 code weights include baked 1.6/1.3/1.0", {1.6, 1.3, 1.0} <= w3, f"weights {sorted(w3)}")

    # rehydration: pointed rows resolve to the exact synthetic text
    got = {d["pointer"].row_idx: d["text"] for d in pm.iterate(v3, slices={"web_quality"})}
    expect_ok = all(got[i] == f"WEB-TEXT s{i // 1000} r{i % 1000}" for i in list(got)[:50])
    check("rehydrated text matches (web L3)", expect_ok and len(got) == len(v3["web_quality"]),
          f"{len(got)} rows")

    # flat export round trip
    out = f"{FIX}/flat_l3.parquet"
    export_flat.export_flat(f"{FIX}/bundle", "L3", out)
    flat = pq.read_table(out).num_rows
    check("flat export row count == L3 view", flat == sum(len(v) for v in v3.values()),
          f"{flat} rows")

    print()
    print("FIXTURE:", "ALL PASS" if not fails else f"{len(fails)} FAILURES: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
