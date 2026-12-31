"""Pass-2 pointer emission — filters + weights -> bitmaps, u8 weights/scores, manifests.

Two entry points:
  emit_slice(slice_id, groups, out_dir)            — reference path: reads each group's
      policy columns from the source parquet (local dir or hf:// repo); exercised by
      scripts/fixture_test.py on the synthetic micro-bundle.
  emit_slice_from_pass1(slice_id, pass1_dir, out_dir) — production path: consumes
      the pass-1 chunk parquets + <chunk>_shards.json sidecars (no re-streaming of the
      source), invoked by build/workflows via the CLI below. Two flavors:
        whole-dir  (--pass1 DIR):   every chunk file already on disk
        stream     (--stream):      fetch THIS slice's pass1-* artifacts from the GitHub
                                   run one at a time, consume, delete (bounded disk:
                                   the pass-1 total is ~76 GB, a runner has ~20 GB)

v4.4-s2 format (2026-12-30), driven by the first full 218/218 scan (run #15):
  * A slice's pool is BIG: FineWeb-2 alone is ~20 TB / 9,577 shards, hundreds of
    millions of rows per pass-1 chunk. A slice-global 32-bit roaring index does not
    fit (web_diversity pool > 2^32 rows) -> keep.roaring is now a CONTAINER of one
    roaring bitmap PER SHARD with LOCAL row indices (each < 2^32 by construction).
    Pointer resolution: shard_idx from shards.parquet (cumulative n_rows), then the
    local bitmap. loader.py/validate.py read the same container.
  * Each emit job consumes ONLY its own sources' chunks (registry slice -> sources);
    before run #15 the emit job downloaded all 218 chunks for every slice (76 GB) and
    died on disk. Policies run through vectorized apply_batch() where implemented
    (web_quality, web_diversity, pdfs; code's nemotron-code prefix is a constant keep)
    with per-row apply() as the reference and fallback — bit-identical by
    scripts/test_policy_vector.py. Scores/weights stream to disk, never python lists.

Contract with loader.py:
  keep.roaring    b"PMXK" + u32 version(2) + u32 n_shards, then per shard
                  u32 len + serialized pyroaring bitmap of LOCAL kept row indices
  scores.u8.shards / weights.u8.shards   per-shard u8 containers: b"PMXS"/b"PMXW" + u32
                  version(1) + u32 n_shards, then per shard u32 raw_len, u32 comp_len,
                  zstd(raw u8). Each shard's bytes align to its keep bitmap's ascending
                  local order (so global order = shard order x local order as before).
                  Scores 0 = unscored; omitted when all-zero. Weights factor x10; omitted
                  when all 10. Per-shard blobs keep loader memory O(shard) even for
                  web_diversity's ~100 %-keep FineWeb-2 pool (billions of rows).
  shards.parquet  one row per shard: source, shard_path, n_rows, row_group_sizes, xxhash64, bytes
  stats.json      kept/pool rows + keep rate + per-source counts (merged by ping.py)

Only policy columns are ever read (column projection); text/content columns are NEVER
touched. A slice with several sources emits ONE keep-set over its sources' shards in
manifest order.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import time

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
import xxhash
import zstandard as zstd
from pyroaring import BitMap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KEEP_MAGIC = b"PMXK"
KEEP_VERSION = 2
U8_MAGICS = {"scores": b"PMXS", "weights": b"PMXW"}
U8_VERSION = 1
VECTOR_BATCH_ROWS = 1_048_576        # vectorized policies: numpy, large batches
ROW_BATCH_ROWS = 50_000               # per-row fallback (to_pylist): small batches
_ZSTD_LEVEL = 19
ENRICH_TYPES = {"__fw2_tier": "string", "__lid_min": "float64", "__rehydrate_w": "int64",
                "__edu_mean": "float64", "__tier3_sample": "bool"}


def _open_parquet(root: str, shard_path: str):
    """Resolve a repo-relative shard path against the source root (local dir or hf:// repo)."""
    path = shard_path if shard_path.startswith("hf://") else f"{root.rstrip('/')}/{shard_path}"
    fh = fsspec.open(path, "rb").open()
    return pq.ParquetFile(fh), fh


def write_keep_container(path: str, bitmaps: list[BitMap]) -> None:
    """v2 keep format: one LOCAL-index roaring bitmap per shard (see module docstring)."""
    with open(path, "wb") as f:
        f.write(KEEP_MAGIC)
        f.write(struct.pack("<II", KEEP_VERSION, len(bitmaps)))
        for bm in bitmaps:
            b = bm.serialize()
            f.write(struct.pack("<I", len(b)))
            f.write(b)


def _open_u8_container(path: str, magic: bytes):
    f = open(path, "wb")
    f.write(magic + struct.pack("<II", U8_VERSION, 0))
    return f


def _append_u8_shard(f, arr: np.ndarray) -> None:
    """Per-shard record: u32 raw_len, u32 comp_len, zstd(raw u8)."""
    raw = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
    c = zstd.ZstdCompressor(level=12).compress(raw)
    f.write(struct.pack("<II", len(raw), len(c)))
    f.write(c)


def read_u8_index(path: str, magic: bytes) -> list[tuple[int, int, int]]:
    """Index of a per-shard u8 container: [(offset, comp_len, raw_len), ...] (no decompress)."""
    idx = []
    with open(path, "rb") as f:
        head = f.read(12)
        if head[:4] != magic:
            raise ValueError(f"{path}: bad u8 container magic")
        version, n = struct.unpack("<II", head[4:])
        if version != U8_VERSION:
            raise ValueError(f"{path}: unsupported u8 container version {version}")
        for _ in range(n):
            raw_len, comp_len = struct.unpack("<II", f.read(8))
            idx.append((f.tell(), comp_len, raw_len))
            f.seek(comp_len, 1)
    return idx


def read_u8_shard(path: str, idx: list[tuple[int, int, int]], i: int) -> np.ndarray:
    off, comp_len, raw_len = idx[i]
    with open(path, "rb") as f:
        f.seek(off)
        raw = zstd.ZstdDecompressor().decompress(f.read(comp_len), max_output_size=raw_len)
    return np.frombuffer(raw, dtype=np.uint8)


def read_keep_container(path: str) -> list[BitMap]:
    with open(path, "rb") as f:
        if f.read(4) != KEEP_MAGIC:
            raise ValueError(f"{path}: not a PointerMix v2 keep container")
        version, n = struct.unpack("<II", f.read(8))
        if version != KEEP_VERSION:
            raise ValueError(f"{path}: unsupported keep container version {version}")
        out = []
        for _ in range(n):
            (ln,) = struct.unpack("<I", f.read(4))
            out.append(BitMap.deserialize(f.read(ln)))
    return out


class SliceSink:
    """Collects one slice's outputs with bounded memory: per-shard bitmaps are serialized
    as each shard completes; scores/weights append to raw temp files and are zstd-streamed
    into the bundle at finalize()."""

    def __init__(self, out_dir: str, slice_id: str):
        self.out_dir, self.slice_id = out_dir, slice_id
        os.makedirs(out_dir, exist_ok=True)
        self.tmp_dir = tempfile.mkdtemp(prefix=".emit_", dir=os.path.dirname(out_dir) or ".")
        self.keep_path = os.path.join(self.tmp_dir, "keep.bin")
        self._keep = open(self.keep_path, "wb")
        self._keep.write(KEEP_MAGIC + struct.pack("<II", KEEP_VERSION, 0))
        self.scores_path = os.path.join(self.tmp_dir, "scores.u8.shards")
        self.weights_path = os.path.join(self.tmp_dir, "weights.u8.shards")
        self._scores = _open_u8_container(self.scores_path, U8_MAGICS["scores"])
        self._weights = _open_u8_container(self.weights_path, U8_MAGICS["weights"])
        self.manifests: list[dict] = []
        self.n_shards = 0
        self.kept = 0
        self.pool = 0
        self.any_score = False
        self.any_weight = False
        self.per_source: dict[str, int] = {}

    def add_shard(self, source: str, shard: dict, local_keep: np.ndarray,
                  scores: np.ndarray, weights: np.ndarray) -> None:
        assert len(local_keep) == len(scores) == len(weights), "keep/scores/weights length mismatch"
        n = int(shard["n_rows"])
        assert n < 2**32, f"{shard['shard_path']}: shard rows exceed the 32-bit index space"
        local_keep = np.ascontiguousarray(local_keep, dtype=np.uint32)
        if len(local_keep):
            assert int(local_keep[-1]) < n, f"{shard['shard_path']}: kept index >= n_rows"
            assert bool(np.all(np.diff(local_keep.astype(np.int64)) > 0)), "kept indices must ascend"
        b = BitMap(local_keep).serialize()
        self._keep.write(struct.pack("<I", len(b)))
        self._keep.write(b)
        _append_u8_shard(self._scores, scores)
        _append_u8_shard(self._weights, weights)
        self.any_score = self.any_score or bool(scores.size and scores.max() > 0)
        self.any_weight = self.any_weight or bool(weights.size and (weights != 10).any())
        self.manifests.append({
            "source": source,
            "shard_path": shard["shard_path"],
            "n_rows": n,
            "row_group_sizes": shard.get("row_group_sizes") or [],
            "xxhash64": xxhash.xxh64(f"{source}/{shard['shard_path']}".encode()).intdigest(),
            "bytes": shard.get("bytes", 0),
        })
        self.per_source[source] = self.per_source.get(source, 0) + len(local_keep)
        self.kept += len(local_keep)
        self.pool += n
        self.n_shards += 1

    def finalize(self) -> dict:
        self._keep.close(); self._scores.close(); self._weights.close()
        with open(self.keep_path, "r+b") as f:          # patch the shard count
            f.seek(len(KEEP_MAGIC) + 4)
            f.write(struct.pack("<I", self.n_shards))
        keep_out = os.path.join(self.out_dir, "keep.roaring")
        shutil.move(self.keep_path, keep_out)
        assert self.kept == sum(len(bm) for bm in read_keep_container(keep_out))
        for src, flag, name, magic in ((self.scores_path, self.any_score, "scores.u8.shards", U8_MAGICS["scores"]),
                                      (self.weights_path, self.any_weight, "weights.u8.shards", U8_MAGICS["weights"])):
            if flag:
                with open(src, "r+b") as f:          # patch the shard count
                    f.seek(8)
                    f.write(struct.pack("<I", self.n_shards))
                shutil.move(src, os.path.join(self.out_dir, name))
            else:
                os.remove(src)
        os.rmdir(self.tmp_dir)
        pq.write_table(pa.table({
            "source": [m["source"] for m in self.manifests],
            "shard_path": [m["shard_path"] for m in self.manifests],
            "n_rows": [m["n_rows"] for m in self.manifests],
            "row_group_sizes": [m["row_group_sizes"] for m in self.manifests],
            "xxhash64": pa.array([m["xxhash64"] for m in self.manifests], type=pa.uint64()),
            "bytes": [m["bytes"] for m in self.manifests],
        }), os.path.join(self.out_dir, "shards.parquet"))
        stats = {"slice_id": self.slice_id, "kept_rows": self.kept,
                 "pool_rows": self.pool,
                 "keep_rate": round(self.kept / max(self.pool, 1), 4),
                 "shards": self.n_shards,
                 "kept_rows_by_source": self.per_source,
                 "format": "keep.roaring v2 per-shard LOCAL-index bitmaps (PMXK); scores/weights.u8.shards per-shard zstd u8 (PMXS/PMXW)"}
        with open(os.path.join(self.out_dir, "stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        return stats


def emit_slice(slice_id: str, groups: list[dict], out_dir: str) -> dict:
    """Emit one slice's pointer files — reference path (reads policy columns from source).

    groups: list of {"source", "policy", "shard_rows", "source_root"} where
      shard_rows: list of {"shard_path", "n_rows", "row_group_sizes", "bytes"} (pass-0 manifest)
    Returns a stats dict for build_log.json.
    """
    sink = SliceSink(out_dir, slice_id)
    for g in groups:
        pol = importlib.import_module(f"policy.{g['policy']}")
        root = g.get("source_root") or f"hf://datasets/{g['source']}"
        for s in g["shard_rows"]:
            pf, fh = _open_parquet(root, s["shard_path"])
            with fh:
                cols = [c for c in pol.PROJECT_COLUMNS if c in pf.schema_arrow.names]
                rows = pf.read(columns=cols).to_pylist()
            assert len(rows) == s["n_rows"], f"{s['shard_path']}: n_rows mismatch vs footer"
            k, sc, w = [], [], []
            for local, row in enumerate(rows):
                keep, s_, w_ = pol.apply(row, pol.CFG)
                if keep:
                    k.append(local)
                    sc.append(int(s_) if s_ is not None else 0)
                    w.append(int(w_) if w_ is not None else 10)
            sink.add_shard(g["source"], s, np.asarray(k, dtype=np.uint32),
                           np.clip(np.asarray(sc, np.int64), 0, 255).astype(np.uint8),
                           np.clip(np.asarray(w, np.int64), 0, 255).astype(np.uint8))
    return sink.finalize()


# slice id -> policy module name where they differ (the synth slice's policy is synth.py)
SLICE_POLICY = {"synth_reasoning": "synth"}


def _slug(repo: str) -> str:
    return repo.split("/")[-1].replace("-", "_").replace(".", "_").lower()


def _load_registry(path: str | None) -> dict:
    return json.load(open(path or os.path.join(_ROOT, "registry.json")))


def slice_repositories(registry: dict, slice_id: str) -> list[str]:
    """Repo names for a slice (single 'source' dict or multi 'sources' list)."""
    s = next(x for x in registry["slices"] if x["id"] == slice_id)
    if "sources" in s:
        return [src["repo"] for src in s["sources"]]
    return [s["source"]["repo"]]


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
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lang_table.json")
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


def _edu_mean(v):
    """finepdfs fw_edu_scores is a PER-PAGE list; the policy thresholds are document
    level -> document mean of the non-null page scores (None when no page scored).
    (Run #15 was the first time real finepdfs chunks reached emit; the per-page list
    shape had only ever been assumed scalar.)"""
    if isinstance(v, (list, tuple, np.ndarray)):
        vals = [float(x) for x in v if x is not None]
        return sum(vals) / len(vals) if vals else None
    return v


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
        row["fw_edu_scores"] = _edu_mean(row.get("fw_edu_scores"))
        h = xxhash.xxh64(f"{shard_path}#{global_idx}".encode()).intdigest()
        keep3 = (h % 4 == 0)
        if (row.get("language") or "").lower().startswith("en"):
            keep3 = keep3 and (h % 10 < 3)          # EN <= ~30% of gap-fill
        row["__tier3_sample"] = keep3
    return row


def enrich_batch(tbl: pa.Table, source: str, slice_id: str, shard_path: str,
                 global_start: int) -> pa.Table:
    """Vectorized twin of _enrich over a RecordBatch-derived Table (same semantics; the
    pdfs tier-3 hash is per row by nature but uses a precomputed prefix)."""
    n = tbl.num_rows
    cols, names = list(tbl.columns), list(tbl.column_names)

    def add(name, arr):
        cols.append(arr)
        names.append(name)

    kind = SOURCE_KIND.get(source)
    if source == "HuggingFaceTB/finemath":
        cfg = pc.cast(pc.fill_null(tbl.column("config"), ""), pa.string())
        base = pc.if_else(pc.match_substring(cfg, "infiwebmath"), "infiwebmath", "finemath")
        four = pc.or_(pc.match_substring(cfg, "4plus"), pc.ends_with(cfg, "4"))
        add("__source_kind", pc.binary_join_element_wise(base, pa.scalar("", pa.string()),
                                                         pc.cast(pc.if_else(four, "4", "3"), pa.string())))
    else:
        add("__source_kind", pa.array(np.full(n, kind, dtype=object), type=pa.string()))
    if source == "HuggingFaceFW/fineweb-2":
        lt = _lang_table()
        keys = list(lt)
        idx = np.asarray(pc.fill_null(pc.index_in(tbl.column("language"), value_set=pa.array(keys)), -1))
        safe = np.maximum(idx, 0)
        tiers = np.asarray([1 if lt[k].get("tier") == 1 else 2 for k in keys])[safe]
        lids = np.asarray([lt[k].get("lid_min", 0.3) for k in keys], dtype=np.float64)[safe]
        tiers[idx < 0] = 2
        lids[idx < 0] = 0.3
        add("__fw2_tier", pa.array(np.where(tiers == 1, "1", "2").astype(object), type=pa.string()))
        add("__lid_min", pa.array(lids, type=pa.float64()))
        cs = np.asarray(pc.fill_null(tbl.column("minhash_cluster_size"), 1)).astype(np.int64)
        cs[cs == 0] = 1
        rehy = np.select([cs <= 1, (cs == 2) | (cs == 3), cs == 4, cs < 100, cs < 1000, np.ones_like(cs, bool)],
                         [10, 10 * cs, 30, 50, 80, 10]).astype(np.int64)
        add("__rehydrate_w", pa.array(rehy, type=pa.int64()))
    if slice_id == "pdfs":
        col = tbl.column("fw_edu_scores")
        if pa.types.is_list(col.type) or pa.types.is_large_list(col.type):
            mean = _list_mean(col)                     # skips null pages; null when none
        else:
            mean = pc.cast(col, pa.float64())
        add("__edu_mean", pc.cast(mean, pa.float64()))
        pre = f"{shard_path}#".encode()
        hs = np.fromiter((xxhash.xxh64_intdigest(pre + str(global_start + i).encode()) for i in range(n)),
                         dtype=np.uint64, count=n)
        keep3 = (hs % 4) == 0
        lang = pc.utf8_lower(pc.fill_null(tbl.column("language"), ""))
        en = np.asarray(pc.starts_with(lang, "en")).astype(bool)
        keep3 = np.where(en, keep3 & ((hs % 10) < 3), keep3)
        add("__tier3_sample", pa.array(keep3, type=pa.bool_()))
    for name, typ in ENRICH_TYPES.items():          # policies reference these unconditionally
        if name not in names:
            add(name, pa.nulls(n, typ))
    return pa.Table.from_arrays(cols, names=names)


def _list_mean(col) -> pa.Array:
    """Mean of the non-null elements of every list (None for empty/all-null lists).
    Accumulated in list order with np.bincount, the same sequential float sum the
    per-row reference (sum(vals)/len(vals)) performs, so the doubles agree."""
    col_arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    flat = pc.list_flatten(col_arr)                  # values of non-null lists only
    parent = np.asarray(pc.list_parent_indices(col_arr))   # parent list of each flattened value
    vals = np.asarray(pc.fill_null(pc.cast(flat, pa.float64()), np.nan))
    n = len(col)
    valid = ~np.isnan(vals)
    sums = np.bincount(parent[valid], weights=vals[valid], minlength=n)[:n]
    cnts = np.bincount(parent[valid], minlength=n)[:n].astype(np.float64)
    with np.errstate(invalid="ignore"):
        mean = np.where(cnts > 0, sums / np.where(cnts > 0, cnts, 1.0), np.nan)
    return pa.array(np.ma.masked_invalid(mean), type=pa.float64())   # NaN -> null


def _null_fill(tbl: pa.Table, pol) -> pa.Table:
    """Absent policy columns arrive as typed nulls so apply_batch can reference them."""
    types = getattr(pol, "COLUMN_TYPES", {})
    cols, names = list(tbl.columns), list(tbl.column_names)
    for c in list(pol.PROJECT_COLUMNS) + ["propella_quality", "propella_edu"]:
        if c not in names:
            cols.append(pa.nulls(tbl.num_rows, types.get(c, "string")))
            names.append(c)
    return pa.Table.from_arrays(cols, names=names)


# --------------------------------------------------------------- pass-1 consumer

def _constant_outcome(pol, source: str):
    """Policy-declared constant outcome for a whole source kind (e.g. code's nemotron
    prefix: keep all, unscored) — no column reads needed, only the sidecar."""
    return getattr(pol, "CONSTANT_KINDS", {}).get(SOURCE_KIND.get(source))


def _process_chunk(side: dict, table_path: str, pol, slice_id: str, sink: SliceSink,
                   global_rows: int) -> int:
    """Stream one pass-1 chunk parquet through the policy, shard by shard.
    Returns the number of rows consumed. Batches are split at shard boundaries so each
    shard's LOCAL keep bitmap is exact."""
    assert _slug(side["source"]) in os.path.basename(table_path), \
        f"{table_path}: sidecar source {side['source']} does not match the file name"
    n_rows_total = sum(s["n_rows"] for s in side["shards"])
    flagged = [s["shard_path"] for s in side["shards"] if s.get("pop_filtered")]
    if flagged:
        # POP_ONLY stack-v3 chunks drop stars<5 rows at scan time; the survivors' source
        # ordinals are gone, so no pointer built from them could be correct. Rescan with
        # POP_ONLY=false (the policy applies the same stars>=5 ladder at emit time).
        raise ValueError(f"{table_path}: {len(flagged)} POP_ONLY-filtered shards (e.g. {flagged[0]}) "
                         "cannot emit pointers (source row ordinals lost); rescan with POP_ONLY=false")
    const = _constant_outcome(pol, side["source"])
    if const is not None:
        # whole-source constant outcome: only the sidecar's footer row counts matter;
        # the parquet may even be column-less (run #15 megamath/finewiki chunks)
        keep_all, sc_all, w_all = const
        assert keep_all is True
        for s in side["shards"]:
            sink.add_shard(side["source"], s, np.arange(s["n_rows"], dtype=np.uint32),
                           np.full(s["n_rows"], sc_all, dtype=np.uint8),
                           np.full(s["n_rows"], w_all, dtype=np.uint8))
        return n_rows_total
    pf = pq.ParquetFile(table_path)
    names = set(pf.schema_arrow.names)
    assert pf.metadata.num_rows == n_rows_total, \
        f"{table_path}: parquet rows {pf.metadata.num_rows} != sidecar {n_rows_total}"

    if not names:
        raise ValueError(f"{table_path}: column-less pass-1 parquet ({side['source']}); declare the "
                         "source kind in the policy's CONSTANT_KINDS or fix the scan projection")
    vectorized = hasattr(pol, "apply_batch")
    avail = [c for c in pol.PROJECT_COLUMNS if c in names]
    if not avail:
        # zero-overlap case (e.g. open-web-math 'date'-only chunks vs the math
        # policy's score columns): read ANY one column as a row carrier so the rows
        # exist — the policy's default branch then applies. Without this the whole
        # source silently vanishes from the bundle.
        avail = [sorted(names)[0]] if names else []
    rows_seen = 0
    shard_i, off_in_shard = 0, 0
    sh_keep: list[np.ndarray] = []
    sh_scores: list[np.ndarray] = []
    sh_weights: list[np.ndarray] = []
    batch_rows = VECTOR_BATCH_ROWS if vectorized else ROW_BATCH_ROWS
    shard_start_global = global_rows
    for batch in pf.iter_batches(batch_size=batch_rows, columns=avail):
        pos = 0
        while pos < batch.num_rows:
            s = side["shards"][shard_i]
            take = min(batch.num_rows - pos, s["n_rows"] - off_in_shard)
            sub = batch.slice(pos, take)
            gstart = shard_start_global + off_in_shard
            if vectorized:
                tbl = enrich_batch(_null_fill(pa.Table.from_batches([sub]), pol),
                                   side["source"], slice_id, s["shard_path"], gstart)
                try:
                    keep, sc, w = pol.apply_batch(tbl, pol.CFG)
                except NotImplementedError:    # policy handles only part of its shape space
                    vectorized = False
                else:
                    keep = np.asarray(keep, dtype=bool)
                    local_keep = np.arange(off_in_shard, off_in_shard + take, dtype=np.uint64)[keep].astype(np.uint32)
                    sc_k = np.asarray(sc, dtype=np.uint8)[keep]
                    w_k = np.asarray(w, dtype=np.uint8)[keep]
            if not vectorized:
                rows = sub.to_pylist()
                k_l, sc_l, w_l = [], [], []
                for local, row in enumerate(rows):
                    _enrich(row, side["source"], slice_id, s["shard_path"], gstart + local)
                    keep_, sc_, w_ = pol.apply(row, pol.CFG)
                    if keep_:
                        k_l.append(off_in_shard + local)
                        sc_l.append(int(sc_) if sc_ is not None else 0)
                        w_l.append(int(w_) if w_ is not None else 10)
                local_keep = np.asarray(k_l, dtype=np.uint32)
                # u8 contract: clip (a negative native score is invalid input, not a wrap)
                sc_k, w_k = (np.clip(np.asarray(sc_l, np.int64), 0, 255).astype(np.uint8),
                             np.clip(np.asarray(w_l, np.int64), 0, 255).astype(np.uint8))
            sh_keep.append(local_keep)
            sh_scores.append(sc_k)
            sh_weights.append(w_k)
            off_in_shard += take
            pos += take
            rows_seen += take
            if off_in_shard == s["n_rows"]:
                sink.add_shard(side["source"], s,
                               np.concatenate(sh_keep), np.concatenate(sh_scores), np.concatenate(sh_weights))
                shard_i += 1
                off_in_shard = 0
                shard_start_global += s["n_rows"]
                sh_keep, sh_scores, sh_weights = [], [], []
    assert shard_i == len(side["shards"]) and rows_seen == n_rows_total, \
        f"{table_path}: consumed {rows_seen} rows over {shard_i}/{len(side['shards'])} shards"
    return rows_seen


def emit_slice_from_pass1(slice_id: str, pass1_dir: str, out_dir: str,
                          policy_name: str | None = None, registry: dict | None = None) -> dict:
    """Production path (whole-dir flavor): consume the pass-1 chunk parquets + sidecars
    already on disk. ONLY this slice's sources' chunks are processed (the registry maps
    each source to exactly one slice)."""
    pol = importlib.import_module(f"policy.{policy_name or SLICE_POLICY.get(slice_id, slice_id)}")
    allowed = {_slug(r) for r in slice_repositories(registry or _load_registry(None), slice_id)}
    sink = SliceSink(out_dir, slice_id)
    t0 = time.time()
    global_rows = processed = 0
    for sc_file in sorted(f for f in os.listdir(pass1_dir) if f.endswith("_shards.json")):
        if not any(s in sc_file for s in allowed):
            continue
        side = json.load(open(os.path.join(pass1_dir, sc_file)))
        if _slug(side["source"]) not in allowed:
            continue
        table_path = os.path.join(pass1_dir, sc_file.replace("_shards.json", ".parquet"))
        if not os.path.exists(table_path):
            continue
        t1 = time.time()
        global_rows += _process_chunk(side, table_path, pol, slice_id, sink, global_rows)
        processed += 1
        _progress(slice_id, sc_file, global_rows, sink.kept, t1)
    assert processed > 0, f"{slice_id}: no pass-1 chunks for sources {sorted(allowed)} in {pass1_dir}"
    stats = sink.finalize()
    _progress(slice_id, f"DONE ({processed} chunks)", global_rows, stats["kept_rows"], t0)
    return stats


# --------------------------------------------------------------- GitHub artifact stream

_ART_RE = re.compile(r"^pass1-all#(?P<slug>[a-z0-9_]+)#(?P<num>\d{4})$")


def _gh_json(url: str, token: str, params: dict | None = None) -> dict:
    for attempt in range(6):
        try:
            r = requests.get(url, headers={"Authorization": f"Bearer {token}",
                                           "Accept": "application/vnd.github+json"},
                             params=params, timeout=120)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.HTTPError, requests.Timeout) as e:
            wait = min(60, 2 ** attempt * 3)
            print(f"[emit] github {e}; retry in {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)
    raise RuntimeError(f"GitHub API kept failing: {url}")


def list_run_artifacts(run_id: str, repo: str, token: str) -> list[dict]:
    out, page = [], 1
    while True:
        d = _gh_json(f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/artifacts",
                     token, {"per_page": 100, "page": page})
        out.extend(d["artifacts"])
        if len(d["artifacts"]) < 100:
            return out
        page += 1


def _download_artifact(url: str, token: str, dst: str) -> None:
    """Download an artifact zip to disk (streamed). requests drops the Authorization
    header on the cross-host redirect to the signed blob URL."""
    for attempt in range(6):
        try:
            with requests.get(url, headers={"Authorization": f"Bearer {token}"},
                              stream=True, timeout=600, allow_redirects=True) as r:
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                with open(dst, "wb") as f:
                    for chunk in r.iter_content(16 * 1024 * 1024):
                        f.write(chunk)
            return
        except (requests.ConnectionError, requests.HTTPError, requests.Timeout) as e:
            wait = min(90, 2 ** attempt * 3)
            print(f"[emit] download {e}; retry in {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)
    raise RuntimeError(f"artifact download kept failing: {url}")


def _extract_chunk_zip(zip_path: str, work_dir: str) -> tuple[str, str]:
    """Pull only the chunk parquet + its sidecar out of an artifact zip."""
    import zipfile
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if m.endswith(".parquet") or m.endswith("_shards.json")]
        assert len(members) == 2, f"{zip_path}: unexpected members {z.namelist()}"
        z.extractall(work_dir, members=members)
    parquet = next(os.path.join(work_dir, m) for m in members if m.endswith(".parquet"))
    sidecar = parquet[:-len(".parquet")] + "_shards.json"
    assert os.path.exists(sidecar), f"{zip_path}: sidecar missing for {parquet}"
    return sidecar, parquet


def emit_slice_stream(slice_id: str, out_dir: str, run_id: str, repo: str, token: str,
                      policy_name: str | None = None, registry: dict | None = None,
                      work_root: str | None = None) -> dict:
    """Production path (stream flavor, CI): list this run's pass1-* artifacts, keep only
    this slice's sources, and for each one download -> consume -> delete. Peak disk is
    one chunk (<= ~1 GB) instead of the 76 GB whole-run pass-1 set that killed run #15's
    emit jobs with 'No space left on device'."""
    pol = importlib.import_module(f"policy.{policy_name or SLICE_POLICY.get(slice_id, slice_id)}")
    allowed = {_slug(r) for r in slice_repositories(registry or _load_registry(None), slice_id)}
    arts = []
    for a in list_run_artifacts(run_id, repo, token):
        m = _ART_RE.match(a["name"])
        if m and m.group("slug") in allowed and not a.get("expired"):
            arts.append((m.group("slug"), int(m.group("num")), a))
    arts.sort(key=lambda t: (t[0], t[1]))        # same order as whole-dir mode
    assert arts, f"{slice_id}: no pass1 artifacts for sources {sorted(allowed)} in run {run_id}"
    print(f"[emit] {slice_id}: {len(arts)} pass-1 artifacts "
          f"({sum(a['size_in_bytes'] for _, _, a in arts) / 1e9:.1f} GB) for sources {sorted(allowed)}", flush=True)
    sink = SliceSink(out_dir, slice_id)
    root = work_root or tempfile.mkdtemp(prefix=f"emit_{slice_id}_")
    os.makedirs(root, exist_ok=True)
    t0 = time.time()
    global_rows = 0
    try:
        for i, (slug, num, a) in enumerate(arts, 1):
            work_dir = os.path.join(root, "chunk")
            shutil.rmtree(work_dir, ignore_errors=True)
            os.makedirs(work_dir)
            t1 = time.time()
            zip_path = os.path.join(root, "chunk.zip")
            _download_artifact(a["archive_download_url"], token, zip_path)
            sidecar, table = _extract_chunk_zip(zip_path, work_dir)
            os.remove(zip_path)
            side = json.load(open(sidecar))
            assert _slug(side["source"]) in allowed, f"{a['name']}: foreign source {side['source']}"
            global_rows += _process_chunk(side, table, pol, slice_id, sink, global_rows)
            shutil.rmtree(work_dir, ignore_errors=True)
            _progress(slice_id, f"[{i}/{len(arts)}] {a['name']}", global_rows, sink.kept, t1)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    stats = sink.finalize()
    _progress(slice_id, "DONE", global_rows, stats["kept_rows"], t0)
    return stats


def _progress(slice_id: str, label: str, rows: int, kept: int, t: float) -> None:
    rss = -1
    if os.path.exists("/proc/self/status"):
        try:
            rss = int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) // 1024
        except Exception:  # noqa: BLE001
            pass
    print(f"EMIT {slice_id} {label} rows_total={rows} kept_so_far={kept} "
          f"secs={time.time() - t:.1f} rss_mb={rss}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="PointerMix pass-2 pointer emission")
    ap.add_argument("--slice", required=True, help="slice id (registry.json)")
    ap.add_argument("--out", required=True, help="bundle output dir (e.g. bundle/slices/)")
    ap.add_argument("--pass1", default="pass1/", help="pass-1 chunk artifact dir (whole-dir flavor)")
    ap.add_argument("--stream", action="store_true",
                    help="fetch this slice's pass1-* artifacts from the GitHub run one at a time")
    ap.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID"), help="GitHub run id (--stream)")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"), help="owner/repo (--stream)")
    ap.add_argument("--registry", default=None, help="registry.json path (default: repo root registry.json)")
    ap.add_argument("--work-root", default=None, help="scratch dir for streamed chunks (--stream)")
    a = ap.parse_args()
    out_dir = os.path.join(a.out, a.slice)
    reg = json.load(open(a.registry)) if a.registry else None
    if a.stream:
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        assert token and a.run_id and a.repo, "--stream needs GITHUB_TOKEN, GITHUB_RUN_ID, GITHUB_REPOSITORY"
        stats = emit_slice_stream(a.slice, out_dir, a.run_id, a.repo, token, registry=reg, work_root=a.work_root)
    else:
        stats = emit_slice_from_pass1(a.slice, a.pass1, out_dir, registry=reg)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
