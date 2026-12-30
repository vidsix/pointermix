"""PointerMix reference loader — realizes L1/L2/L3 level views and rehydrates pointed rows.

Pointer = (slice_id, shard_idx, row_idx). Files per slice:
  shards.parquet    one row per source shard: source, shard_path, n_rows, row_group_sizes, xxhash64, bytes
  keep.roaring      v2 container (magic PMXK): one roaring bitmap PER SHARD of LOCAL kept row
                    indices (the L3 keep-set = maximal level). A shard's rows sit at
                    [start_i, start_i + n_rows) of the slice's global row space
                    (cumulative n_rows over shards.parquet order), so a pointer's
                    global row_idx = start_i + local. Per-shard bitmaps keep the index
                    32-bit even though a slice pool (FineWeb-2: 20 TB / 9,577 shards)
                    exceeds 2^32 rows.
  weights.u8.shards  per-shard zstd u8 containers (magic PMXS/PMXW): one blob per shard, each
  scores.u8.shards   aligned to that shard's keep bitmap order; scores 0 = unscored (omitted
                     when all-zero), weights factor x10 (omitted when all 10). Loading is O(shard).

Level realization: rank kept rows on (score desc, row_idx asc) — or plain row_idx when unscored —
then prefix-cut at the per-source row target from build_log.json. Cuts are prefixes of one fixed
order, so L1 subset of L2 subset of L3 holds by construction (gate G4 tests it bitwise).
Weights apply only at L3 (x/10); L1/L2 clamp to 1.0.

Two realization APIs:
  realize(level)        materializes {slice: [Pointer, ...]} — for small bundles/tests;
                        refuses slices whose keep-set exceeds max_realize_rows (default 25M).
  iter_level(level, slice_id)  generator over the SAME order, O(shard) memory — works for
                        billion-row keep-sets (web_diversity, web_quality).

The build never ships text; rehydration reads only the pointed row-groups from the source repos.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import fsspec
import numpy as np
import pyarrow.parquet as pq
import zstandard as zstd
from pyroaring import BitMap

LEVELS = ("L1", "L2", "L3")
KEEP_MAGIC = b"PMXK"


@dataclass(frozen=True)
class Pointer:
    slice_id: str
    source: str          # source repo id (e.g. "HuggingFaceFW/fineweb-edu")
    shard_idx: int
    row_idx: int         # SLICE-global row index (shard start + local row)
    score: int           # u8 quantized native score (0 = unscored)
    weight: float        # 1.0 at L1/L2; u8/10 at L3


def _repo_base(base: str) -> str:
    """Accept a local directory or an HF dataset repo id."""
    if os.path.isdir(base):
        return str(Path(base).resolve())
    return f"hf://datasets/{base}"


def read_keep_container(path: str) -> list[BitMap]:
    """v2 keep format: b'PMXK' + u32 version(2) + u32 n_shards, then per shard
    u32 len + serialized roaring bitmap of LOCAL kept row indices."""
    with open(path, "rb") as f:
        if f.read(4) != KEEP_MAGIC:
            raise ValueError(f"{path}: not a PointerMix v2 keep container (magic)")
        version, n = struct.unpack("<II", f.read(8))
        if version != 2:
            raise ValueError(f"{path}: unsupported keep container version {version}")
        out = []
        for _ in range(n):
            (ln,) = struct.unpack("<I", f.read(4))
            out.append(BitMap.deserialize(f.read(ln)))
        return out


class PointerMix:
    def __init__(self, base: str, max_realize_rows: int = 25_000_000):
        self.base = _repo_base(base)
        with open(os.path.join(self.base, "registry.json"), "rb") as f:
            self.registry = json.load(f)
        with open(os.path.join(self.base, "build_log.json"), "rb") as f:
            self.build_log = json.load(f)
        self.max_realize_rows = max_realize_rows
        self._slice_cache: dict[str, dict] = {}

    # ------------------------------------------------------------------ files

    def _load_slice(self, slice_id: str) -> dict:
        if slice_id in self._slice_cache:
            return self._slice_cache[slice_id]
        d = os.path.join(self.base, "slices", slice_id)
        shards = pq.read_table(os.path.join(d, "shards.parquet")).to_pylist()
        bitmaps = read_keep_container(os.path.join(d, "keep.roaring"))
        assert len(bitmaps) == len(shards), \
            f"{slice_id}: keep container has {len(bitmaps)} shard bitmaps, shards.parquet {len(shards)} rows"
        starts = np.cumsum([0] + [int(s["n_rows"]) for s in shards]).astype(np.int64)   # len n+1
        kept_per_shard = np.asarray([len(bm) for bm in bitmaps], dtype=np.int64)
        kept_base = np.cumsum([0] + kept_per_shard.tolist()).astype(np.int64)          # len n+1
        kept_total = int(kept_base[-1])
        for i, (sh, bm) in enumerate(zip(shards, bitmaps)):       # LOCAL index < shard rows
            if len(bm) and int(bm.max()) >= int(sh["n_rows"]):
                raise ValueError(f"{slice_id}: shard {i} ({sh['shard_path']}) has a kept index >= n_rows")

        # per-shard u8 containers; emit omits them when all-zero (scores) / all-10
        # (weights), so presence == "scored" / "weighted". Loaded lazily per shard.
        wz_path = os.path.join(d, "weights.u8.shards")
        weights = read_u8_index(wz_path, U8_MAGICS["weights"]) if os.path.exists(wz_path) else None
        sc_path = os.path.join(d, "scores.u8.shards")
        scores = read_u8_index(sc_path, U8_MAGICS["scores"]) if os.path.exists(sc_path) else None
        assert scores is None or len(scores) == len(shards), f"{slice_id}: scores container shard count mismatch"
        assert weights is None or len(weights) == len(shards), f"{slice_id}: weights container shard count mismatch"

        default_repo = _single_source_repo(self.registry, slice_id)
        source_of_shard = [sh.get("source", default_repo) for sh in shards]
        self._slice_cache[slice_id] = {
            "shards": shards, "bitmaps": bitmaps, "starts": starts, "kept_base": kept_base,
            "kept_total": kept_total, "scores": scores, "weights": weights,   # container indexes
            "scores_path": sc_path, "weights_path": wz_path,
            "source_of_shard": source_of_shard, "default_repo": default_repo,
        }
        return self._slice_cache[slice_id]

    def _source_for_shard(self, slice_id: str, shard_idx: int) -> tuple[str, dict]:
        """Map shard_idx -> (source repo, shard manifest row)."""
        sl = self._load_slice(slice_id)
        return sl["source_of_shard"][shard_idx], sl["shards"][shard_idx]

    # --------------------------------------------------------------- keep-set

    def kept_total(self, slice_id: str) -> int:
        return int(self._load_slice(slice_id)["kept_total"])

    def shard_starts(self, slice_id: str) -> np.ndarray:
        """Global row offset of every shard (plus the end sentinel)."""
        return self._load_slice(slice_id)["starts"]

    def kept_in_shard(self, slice_id: str, shard_idx: int) -> np.ndarray:
        """LOCAL kept row indices of one shard (uint32, ascending). O(shard) memory."""
        return np.asarray(self._load_slice(slice_id)["bitmaps"][shard_idx].to_array(), dtype=np.uint32)

    def keep_idx(self, slice_id: str) -> np.ndarray:
        """Global (int64) kept row indices in ascending order. Materializes the whole
        keep-set — use kept_in_shard/iter_level for billion-row slices."""
        sl = self._load_slice(slice_id)
        parts = [sl["starts"][i] + self.kept_in_shard(slice_id, i).astype(np.int64)
                 for i in range(len(sl["bitmaps"]))]
        return np.concatenate(parts) if parts else np.asarray([], dtype=np.int64)

    def shards_of_source(self, slice_id: str, source: str) -> list[int]:
        sl = self._load_slice(slice_id)
        return [i for i, s in enumerate(sl["source_of_shard"]) if s == source]

    # -------------------------------------------------------------- level view

    def _targets_m(self, slice_id: str) -> dict[str, dict[str, float]]:
        return self.build_log["level_rows_m"][slice_id]        # {source: {"L1": m, ...}}

    def row_target_m(self, slice_id: str, level: str) -> int:
        return int(sum(v.get(level, 0) for v in self.build_log["level_rows_m"][slice_id].values()))

    def _shard_kept(self, sl: dict, i: int):
        """One shard's kept rows as aligned arrays: local idx, global row, keep position,
        scores (or None), weights (or None). O(shard) memory — the unit of all streaming."""
        local = np.asarray(sl["bitmaps"][i].to_array(), dtype=np.int64)
        pos = sl["kept_base"][i] + np.arange(len(local), dtype=np.int64)
        sc = read_u8_shard(sl["scores_path"], sl["scores"], i) if sl["scores"] is not None else None
        wt = read_u8_shard(sl["weights_path"], sl["weights"], i) if sl["weights"] is not None else None
        assert sc is None or len(sc) == len(local), "scores shard/keep length mismatch"
        assert wt is None or len(wt) == len(local), "weights shard/keep length mismatch"
        return local, sl["starts"][i] + local, pos, sc, wt

    def _iter_source_order(self, slice_id: str, source: str):
        """Yield (shard_idx, local, rows, pos, sc, wt) per shard in manifest order —
        the level order for UNSCORED slices (plain row order)."""
        sl = self._load_slice(slice_id)
        for i in self.shards_of_source(slice_id, source):
            local, rows, pos, sc, wt = self._shard_kept(sl, i)
            yield i, local, rows, pos, sc, wt

    def _iter_source_ranked(self, slice_id: str, source: str):
        """Same per-shard tuples but emitted bucket by bucket (score desc), shards in
        manifest order inside a bucket -> exactly (score desc, global row asc).
        Pass 1 builds a 256-bucket score histogram per shard (O(total kept) once);
        pass 2 visits, per bucket, only the shards that hold that bucket — so
        low-cardinality scores (fineweb-2/dclm: 1-2 distinct values) cost ~1 pass."""
        sl = self._load_slice(slice_id)
        idxs = self.shards_of_source(slice_id, source)
        hist = np.zeros((len(idxs), 256), dtype=np.int64)
        for k, i in enumerate(idxs):
            sc = self._shard_kept(sl, i)[3]
            hist[k] = np.bincount(sc, minlength=256)
        for b in range(255, -1, -1):
            if not hist[:, b].any():
                continue
            for k in np.nonzero(hist[:, b])[0]:
                i = idxs[k]
                local, rows, pos, sc, wt = self._shard_kept(sl, i)
                m = sc == b
                yield i, local[m], rows[m], pos[m], sc[m], (wt[m] if wt is not None else None)

    def iter_level(self, level: str, slice_id: str):
        """Generate the level's Pointers for one slice lazily (prefix of the fixed order
        per source, cut at the source's row target). Yields in build_log source order."""
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {level}")
        sl = self._load_slice(slice_id)
        weights = sl["weights"]
        stream = self._iter_source_order if sl["scores"] is None else self._iter_source_ranked
        for source, tgt in self._targets_m(slice_id).items():
            kept_src = int(sum(sl["kept_base"][i + 1] - sl["kept_base"][i]
                               for i in self.shards_of_source(slice_id, source)))
            cut = int(min(tgt.get(level, 0) * 1_000_000, kept_src))
            n = 0
            for i, local, rows, pos, sc, wt in stream(slice_id, source):
                for k in range(len(rows)):
                    if n >= cut:
                        break
                    w = (float(wt[k]) / 10.0) if (weights is not None and level == "L3") else 1.0
                    yield Pointer(slice_id, source, i, int(rows[k]), 0 if sc is None else int(sc[k]), w)
                    n += 1
                if n >= cut:
                    break

    def realize(self, level: str, slices: list[str] | None = None) -> dict[str, list[Pointer]]:
        """Realize a level view: {slice_id: [Pointer, ...]}. Pure, deterministic, nested.
        Materializes pointers; refuses keep-sets above max_realize_rows — use iter_level
        (or raise max_realize_rows deliberately) for the billion-row slices."""
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {level}")
        slices = slices or [s["id"] for s in self.registry["slices"]]
        heavy = [s for s in slices if self.kept_total(s) > self.max_realize_rows]
        if heavy:
            raise RuntimeError(f"realize() materializes every kept pointer; keep-set of {heavy} exceeds "
                               f"max_realize_rows={self.max_realize_rows:,}. Stream them with "
                               f"iter_level(level, slice_id) or raise PointerMix(..., max_realize_rows=...).")
        return {sid: list(self.iter_level(level, sid)) for sid in slices}

    # ------------------------------------------------------------- rehydration

    def iterate(self, view: dict[str, list[Pointer]], text_column: str | None = None,
                slices: set[str] | None = None):
        """Yield {'text', 'pointer', ...} by reading ONLY the pointed row-groups.
        Groups pointers per shard so each shard row-group is fetched once."""
        grouped: dict[tuple[str, int], list[Pointer]] = {}
        for slice_id, ptrs in view.items():
            if slices is not None and slice_id not in slices:
                continue
            for p in ptrs:
                grouped.setdefault((p.slice_id, p.shard_idx), []).append(p)
        for (slice_id, shard_idx), ptrs in sorted(grouped.items()):
            source, shard = self._source_for_shard(slice_id, shard_idx)
            col = text_column or self.build_log.get("text_columns", {}).get(source, "text")
            path = f"{self._source_base(source)}/{shard['shard_path']}"
            # pointer row_idx is SLICE-global; row-group offsets are shard-local
            shard_start = int(self._load_slice(slice_id)["starts"][shard_idx])
            with fsspec.open(path, "rb") as fh:
                pf = pq.ParquetFile(fh)
                rg_sizes = shard.get("row_group_sizes") or _rg_sizes_from_footer(pf)
                if sum(rg_sizes) != shard.get("n_rows", sum(rg_sizes)):
                    rg_sizes = _rg_sizes_from_footer(pf)   # manifest drift -> trust the footer
                pos_of = {p.row_idx: p for p in ptrs}
                local_all = sorted(p.row_idx - shard_start for p in ptrs)
                offset = 0
                li = 0
                for rg in range(len(rg_sizes)):
                    lo, hi = offset, offset + rg_sizes[rg]          # shard-local bounds
                    offset = hi
                    if li >= len(local_all) or local_all[li] >= hi:
                        continue
                    local_rows = []
                    while li < len(local_all) and local_all[li] < hi:
                        local_rows.append(local_all[li]); li += 1
                    tbl = pf.read_row_group(rg, columns=[col])
                    arr = tbl.column(col).to_pylist()
                    for local in local_rows:
                        yield {"text": arr[local - lo], "pointer": pos_of[shard_start + local]}

    def _source_base(self, source: str) -> str:
        pins = self.registry.get("source_base", {})
        return pins.get(source, f"hf://datasets/{source}")


# ------------------------------------------------------------------- helpers

U8_MAGICS = {"scores": b"PMXS", "weights": b"PMXW"}
U8_VERSION = 1


def read_u8_index(path: str, magic: bytes) -> list[tuple[int, int, int]]:
    """Index of a per-shard u8 container: [(offset, comp_len, raw_len), ...] — no decompress.
    Record layout per shard: u32 raw_len, u32 comp_len, zstd(raw u8) aligned to the shard's
    keep bitmap order."""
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
    """Decompress ONE shard's u8 vector (O(shard) memory)."""
    off, comp_len, raw_len = idx[i]
    with open(path, "rb") as f:
        f.seek(off)
        raw = zstd.ZstdDecompressor().decompress(f.read(comp_len), max_output_size=raw_len)
    return np.frombuffer(raw, dtype=np.uint8)


def _rg_sizes_from_footer(pf) -> list[int]:
    return [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]


def _single_source_repo(registry: dict, slice_id: str) -> str:
    sl = next(s for s in registry["slices"] if s["id"] == slice_id)
    src = sl.get("source") or (sl.get("sources") or [{}])[0]
    return src.get("repo", "")


def nesting_violations(view_small: dict[str, list[Pointer]],
                       view_large: dict[str, list[Pointer]]) -> list[str]:
    """Gate G4 helper: report slices where the smaller level is not a subset of the larger."""
    bad = []
    for sid, small in view_small.items():
        a = {(p.source, p.shard_idx, p.row_idx) for p in small}
        b = {(p.source, p.shard_idx, p.row_idx) for p in view_large[sid]}
        if not a <= b:
            bad.append(sid)
    return bad
