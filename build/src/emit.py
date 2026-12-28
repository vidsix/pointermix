"""Pass-2 pointer emission — filters + weights -> bitmaps, u8 weights/scores, manifests.

Two entry points:
  emit_slice(slice_id, groups, out_dir)            — reference path: reads each group's
      policy columns from the source parquet (local dir or hf:// repo); exercised by
      scripts/fixture_test.py on the synthetic micro-bundle.
  emit_slice_from_pass1(slice_id, pass1_dir, out_dir, plan) — production path: consumes
      the pass-1 chunk parquets + <chunk>_shards.json sidecars (no re-streaming of the
      source), invoked by build/workflows via the CLI below.

Contract with loader.py:
  keep.roaring    roaring bitmap of kept row indices (GLOBAL across the slice's sources/shards)
  scores.u8.zst   zstd numpy.uint8 aligned to ASCENDING kept-row order; 0 = unscored
  weights.u8.zst  zstd numpy.uint8 aligned to ASCENDING kept-row order; factor x10
  shards.parquet  one row per shard: source, shard_path, n_rows, row_group_sizes, xxhash64, bytes
  stats.json      kept/pool rows + keep rate (merged into build_log.json by ping.py)

Only policy columns are ever read (column projection); text/content columns are NEVER
touched. Groups: one entry per (source, policy) — a slice with several sources emits ONE
global keep-set.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash
import zstandard as zstd
from pyroaring import BitMap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _open_parquet(root: str, shard_path: str):
    """Resolve a repo-relative shard path against the source root (local dir or hf:// repo)."""
    path = shard_path if shard_path.startswith("hf://") else f"{root.rstrip('/')}/{shard_path}"
    fh = fsspec.open(path, "rb").open()
    return pq.ParquetFile(fh), fh


def _write_outputs(out_dir: str, slice_id: str, keep_idx: list[int],
                   scores: list[int], weights: list[int], manifests: list[dict]) -> dict:
    """Shared writer: bitmaps + u8 arrays + shard manifest parquet + stats.json."""
    os.makedirs(out_dir, exist_ok=True)
    bm = BitMap(keep_idx)
    open(os.path.join(out_dir, "keep.roaring"), "wb").write(bm.serialize())
    if any(scores):
        open(os.path.join(out_dir, "scores.u8.zst"), "wb").write(
            zstd.ZstdCompressor(level=19).compress(np.asarray(scores, dtype=np.uint8).tobytes()))
    if any(w != 10 for w in weights):
        open(os.path.join(out_dir, "weights.u8.zst"), "wb").write(
            zstd.ZstdCompressor(level=19).compress(np.asarray(weights, dtype=np.uint8).tobytes()))
    pq.write_table(pa.table({
        "source": [m["source"] for m in manifests],
        "shard_path": [m["shard_path"] for m in manifests],
        "n_rows": [m["n_rows"] for m in manifests],
        "row_group_sizes": [m["row_group_sizes"] for m in manifests],
        "xxhash64": pa.array([m["xxhash64"] for m in manifests], type=pa.uint64()),
        "bytes": [m["bytes"] for m in manifests],
    }), os.path.join(out_dir, "shards.parquet"))
    stats = {"slice_id": slice_id, "kept_rows": len(keep_idx),
             "pool_rows": sum(m["n_rows"] for m in manifests),
             "keep_rate": round(len(keep_idx) / max(sum(m["n_rows"] for m in manifests), 1), 4)}
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def emit_slice(slice_id: str, groups: list[dict], out_dir: str) -> dict:
    """Emit one slice's pointer files — reference path (reads policy columns from source).

    groups: list of {"source", "policy", "shard_rows", "source_root"} where
      shard_rows: list of {"shard_path", "n_rows", "row_group_sizes", "bytes"} (pass-0 manifest)
    Returns a stats dict for build_log.json.
    """
    keep_idx, scores, weights = [], [], []
    manifests = []
    start = 0
    for g in groups:
        pol = importlib.import_module(f"policy.{g['policy']}")
        root = g.get("source_root") or f"hf://datasets/{g['source']}"
        for s in g["shard_rows"]:
            pf, fh = _open_parquet(root, s["shard_path"])
            with fh:
                cols = [c for c in pol.PROJECT_COLUMNS if c in pf.schema_arrow.names]
                rows = pf.read(columns=cols).to_pylist()
            assert len(rows) == s["n_rows"], f"{s['shard_path']}: n_rows mismatch vs footer"
            for local, row in enumerate(rows):
                keep, sc, w = pol.apply(row, pol.CFG)
                if keep:
                    keep_idx.append(start + local)
                    scores.append(int(sc) if sc is not None else 0)
                    weights.append(int(w) if w is not None else 10)
            manifests.append({
                "source": g["source"],
                "shard_path": s["shard_path"],
                "n_rows": s["n_rows"],
                "row_group_sizes": s.get("row_group_sizes") or [],
                "xxhash64": xxhash.xxh64(f"{g['source']}/{s['shard_path']}".encode()).intdigest(),
                "bytes": s.get("bytes", 0),
            })
            start += s["n_rows"]
    return _write_outputs(out_dir, slice_id, keep_idx, scores, weights, manifests)


def _slug(repo: str) -> str:
    return repo.split("/")[-1].replace("-", "_").replace(".", "_").lower()


# ------------------------------------------------------------------ enrichment
# Pass-1 chunk parquets carry ONLY the slim metadata columns the policies
# consume; per-source routing (__source_kind) and per-language gates are
# injected HERE from the sidecar source + build/lang_table.json (real
# per-language thresholds extracted from the FineWeb-2 repo configs,
# 1,929 GlotLID language codes, 2026-12-28).
SOURCE_KIND = {
    "mlfoundations/dclm-baseline-1.0": "dclm",
    "HuggingFaceFW/fineweb-2": "fineweb-2",
    "HuggingFaceFW/finewiki": "finewiki",
    "HuggingFaceTB/finemath": "finemath3",        # refined per-row by 'config'
    "open-web-math/open-web-math": "owm",
    "IFM/MegaMath": "megamath",
    "HuggingFaceTB/stack-edu": "stack-edu",
    "HuggingFaceCode/stack-v3-train": "stack-v3",
    "nvidia/Nemotron-Pretraining-Code-v3": "nemotron-code",
    "HuggingFaceFW/finepdfs-edu": "finepdfs-edu",
    "HuggingFaceFW/finepdfs": "finepdfs",
    "HuggingFaceFW/fineweb-edu": "fineweb-edu",
    "nvidia/Nemotron-Pretraining-Specialized-v1": "nemotron-spec",
}

_LANG_TABLE = None


def _lang_table() -> dict:
    global _LANG_TABLE
    if _LANG_TABLE is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "lang_table.json")
        try:
            _LANG_TABLE = json.load(open(path))
        except Exception:
            _LANG_TABLE = {}
    return _LANG_TABLE


def _rehydrate_w(cluster_size) -> int:
    """FineWeb-2 documented re-hydration curve (u8 = x10)."""
    try:
        n = int(cluster_size or 1)
    except (TypeError, ValueError):
        n = 1
    if n <= 1:
        return 10
    if n in (2, 3):
        return 10 * n
    if n == 4:
        return 30
    if n < 100:
        return 50
    if n < 1000:
        return 80
    return 10                    # >=1000: very large clusters are low quality


def _enrich(row: dict, source: str, slice_id: str, shard_path: str, global_idx: int) -> dict:
    """Inject routing/enrichment fields the policies read (never source data)."""
    kind = SOURCE_KIND.get(source)
    if source == "HuggingFaceTB/finemath":
        cfg = str(row.get("config") or "")
        base = "infiwebmath" if "infiwebmath" in cfg else "finemath"
        kind = base + ("4" if "4plus" in cfg or cfg.endswith("4") else "3")
    row["__source_kind"] = kind
    if source == "HuggingFaceFW/fineweb-2":
        lang = row.get("language") or ""
        info = _lang_table().get(lang) or {}
        row["__fw2_tier"] = "1" if info.get("tier") == 1 else "2"
        row["__lid_min"] = info.get("lid_min", 0.3)
        row["__rehydrate_w"] = _rehydrate_w(row.get("minhash_cluster_size"))
    if slice_id == "pdfs":
        h = xxhash.xxh64(f"{shard_path}#{global_idx}".encode()).intdigest()
        keep3 = (h % 4 == 0)
        if (row.get("language") or "").lower().startswith("en"):
            keep3 = keep3 and (h % 10 < 3)          # EN <= ~30% of gap-fill
        row["__tier3_sample"] = keep3
    return row


def slice_repositories(registry: dict, slice_id: str) -> list[str]:
    """Repo names for a slice (single 'source' dict or multi 'sources' list)."""
    s = next(x for x in registry["slices"] if x["id"] == slice_id)
    if "sources" in s:
        return [src["repo"] for src in s["sources"]]
    return [s["source"]["repo"]]


def emit_slice_from_pass1(slice_id: str, pass1_dir: str, out_dir: str,
                          policy_name: str | None = None) -> dict:
    """Production path: consume pass-1 chunk parquets + sidecars (no source re-stream).

    Chunk files: <pass1>/<chunk id with # -> _>.parquet and ..._shards.json; the sidecar
    carries the ORIGINAL source shard boundaries so global row indexing is preserved.
    """
    pol = importlib.import_module(f"policy.{policy_name or slice_id}")
    keep_idx, scores, weights = [], [], []
    manifests = []
    chunk_files = sorted(f for f in os.listdir(pass1_dir) if f.endswith("_shards.json"))
    start = 0
    for sc_file in chunk_files:
        side = json.load(open(os.path.join(pass1_dir, sc_file)))
        if _slug(side["source"]) not in sc_file:
            continue
        table_path = os.path.join(pass1_dir, sc_file.replace("_shards.json", ".parquet"))
        if not os.path.exists(table_path):
            continue
        schema_names = set(pq.ParquetFile(table_path).schema_arrow.names)
        avail = [c for c in pol.PROJECT_COLUMNS if c in schema_names]
        if not avail:
            # zero-overlap case (e.g. open-web-math: 'date'-only chunks vs the math
            # policy's score columns): read ANY one column as a row carrier so
            # the rows exist — the policy's default-keep branch then applies.
            # Without this, pq.read_table(columns=[]) returns 0 rows and the
            # whole source silently vanishes from the bundle.
            avail = [sorted(schema_names)[0]] if schema_names else []
        tbl = pq.read_table(table_path, columns=avail)
        rows = tbl.to_pylist()
        pos = 0
        for s in side["shards"]:
            chunk_rows = rows[pos:pos + s["n_rows"]]
            pos += s["n_rows"]
            for local, row in enumerate(chunk_rows):
                _enrich(row, side["source"], slice_id, s["shard_path"], start + local)
                keep, sc, w = pol.apply(row, pol.CFG)
                if keep:
                    keep_idx.append(start + local)
                    scores.append(int(sc) if sc is not None else 0)
                    weights.append(int(w) if w is not None else 10)
            manifests.append({
                "source": side["source"],
                "shard_path": s["shard_path"],
                "n_rows": s["n_rows"],
                "row_group_sizes": s.get("row_group_sizes") or [],
                "xxhash64": xxhash.xxh64(f"{side['source']}/{s['shard_path']}".encode()).intdigest(),
                "bytes": s.get("bytes", 0),
            })
            start += s["n_rows"]
    return _write_outputs(out_dir, slice_id, keep_idx, scores, weights, manifests)


def main() -> None:
    ap = argparse.ArgumentParser(description="PointerMix pass-2 pointer emission")
    ap.add_argument("--slice", required=True, help="slice id (registry.json)")
    ap.add_argument("--out", required=True, help="bundle output dir (e.g. bundle/slices/)")
    ap.add_argument("--pass1", default="pass1/", help="pass-1 chunk artifact dir")
    a = ap.parse_args()
    out_dir = os.path.join(a.out, a.slice)
    stats = emit_slice_from_pass1(a.slice, a.pass1, out_dir)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
