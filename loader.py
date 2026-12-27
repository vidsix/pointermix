"""PointerMix reference loader — realizes L1/L2/L3 level views and rehydrates pointed rows.

Pointer = (slice_id, shard_idx, row_idx). Files per slice:
  shards.parquet    one row per source shard: shard_path, n_rows, row_group_sizes, xxhash64, bytes
  keep.roaring      roaring bitmap of kept row indices (L3 keep-set = maximal level)
  weights.u8.zst    zstd numpy.uint8, L3 weight per kept row x10, aligned to ascending row order
  scores.u8.zst     zstd numpy.uint8, native score per kept row (encoding pinned in build_log.json),
                    aligned to ascending row order; 0 everywhere = unscored (row-order prefix source)

Level realization: rank kept rows on (score desc, row_idx asc) — or plain row_idx when unscored —
then prefix-cut at the per-source row target from build_log.json. Cuts are prefixes of one fixed
order, so L1 subset of L2 subset of L3 holds by construction (gate G4 tests it bitwise).
Weights apply only at L3 (x/10); L1/L2 clamp to 1.0.

The build never ships text; rehydration reads only the pointed row-groups from the source repos.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import fsspec
import numpy as np
import pyarrow.parquet as pq
import zstandard as zstd

try:
    from pyroaring import BitMap
except ImportError:  # pragma: no cover
    BitMap = None

LEVELS = ("L1", "L2", "L3")


@dataclass(frozen=True)
class Pointer:
    slice_id: str
    source: str          # source repo id (e.g. "HuggingFaceFW/fineweb-edu")
    shard_idx: int
    row_idx: int
    score: int           # u8 quantized native score (0 = unscored)
    weight: float        # 1.0 at L1/L2; u8/10 at L3


def _repo_base(base: str) -> str:
    """Accept a local directory or an HF dataset repo id."""
    if os.path.isdir(base):
        return str(Path(base).resolve())
    return f"hf://datasets/{base}"


class PointerMix:
    def __init__(self, base: str):
        self.base = _repo_base(base)
        with open(os.path.join(self.base, "registry.json"), "rb") as f:
            self.registry = json.load(f)
        with open(os.path.join(self.base, "build_log.json"), "rb") as f:
            self.build_log = json.load(f)
        self._slice_cache: dict[str, dict] = {}

    # ------------------------------------------------------------------ files

    def _load_slice(self, slice_id: str) -> dict:
        if slice_id in self._slice_cache:
            return self._slice_cache[slice_id]
        d = os.path.join(self.base, "slices", slice_id)
        shards = pq.read_table(os.path.join(d, "shards.parquet")).to_pylist()
        keep = BitMap.deserialize(open(os.path.join(d, "keep.roaring"), "rb").read())
        keep_idx = np.asarray(sorted(keep), dtype=np.int64)

        wz_path = os.path.join(d, "weights.u8.zst")
        weights = _read_u8(wz_path) if os.path.exists(wz_path) else None
        sc_path = os.path.join(d, "scores.u8.zst")
        scores = _read_u8(sc_path) if os.path.exists(sc_path) else None
        if scores is None or int(scores.max(initial=0)) == 0:
            scores = None  # unscored source -> pure row-order prefix

        assert weights is None or len(weights) == len(keep_idx), f"{slice_id}: weights/keep length mismatch"
        assert scores is None or len(scores) == len(keep_idx), f"{slice_id}: scores/keep length mismatch"
        # ascending row order alignment (emit.py contract)
        assert keep_idx.dtype == np.int64
        self._slice_cache[slice_id] = {"shards": shards, "keep": keep_idx,
                                       "weights": weights, "scores": scores}
        return self._slice_cache[slice_id]

    def _source_for_shard(self, slice_id: str, shard_idx: int) -> tuple[str, dict]:
        """Map shard_idx -> (source repo, shard manifest row). Each slice's shards.parquet
        carries a source column when the slice has multiple sources."""
        sl = self._load_slice(slice_id)
        row = sl["shards"][shard_idx]
        src = row.get("source", _single_source_repo(self.registry, slice_id))
        return src, row

    # -------------------------------------------------------------- level view

    def realize(self, level: str, slices: list[str] | None = None) -> dict[str, list[Pointer]]:
        """Realize a level view: {slice_id: [Pointer, ...]}. Pure, deterministic, nested."""
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {level}")
        slices = slices or [s["id"] for s in self.registry["slices"]]
        targets = self.build_log["level_rows_m"]          # {slice: {source: {"L1": m, ...}}}
        out: dict[str, list[Pointer]] = {}
        for slice_id in slices:
            sl = self._load_slice(slice_id)
            keep, scores, weights = sl["keep"], sl["scores"], sl["weights"]
            # rank: score desc, row_idx asc — or row_idx asc when unscored
            if scores is not None:
                order = np.lexsort((keep, -scores.astype(np.int32)))
            else:
                order = np.arange(len(keep))
            shards = sl["shards"]
            default_repo = _single_source_repo(self.registry, slice_id)
            src_of_shard = [sh.get("source", default_repo) for sh in shards]
            starts = np.cumsum([0] + [int(sh["n_rows"]) for sh in shards])
            # partition the global order by source, then prefix-cut each source at its target
            by_source: dict[str, list[int]] = {}
            for pos in order:
                row_idx = int(keep[pos])
                si = int(np.searchsorted(starts, row_idx, side="right") - 1)
                by_source.setdefault(src_of_shard[si], []).append(int(pos))
            per_source = targets[slice_id]
            ptrs: list[Pointer] = []
            for source, tgt in per_source.items():
                positions = by_source.get(source, [])
                cut = int(min(tgt.get(level, 0) * 1_000_000, len(positions)))  # targets in millions
                for pos in positions[:cut]:
                    row_idx = int(keep[pos])
                    shard_idx = _shard_for_row(shards, row_idx)
                    w = (weights[pos] / 10.0) if (weights is not None and level == "L3") else 1.0
                    ptrs.append(Pointer(slice_id, source, shard_idx, row_idx,
                                        int(scores[pos]) if scores is not None else 0, w))
            out[slice_id] = ptrs
        return out

    def row_target_m(self, slice_id: str, level: str) -> int:
        return int(sum(v.get(level, 0) for v in self.build_log["level_rows_m"][slice_id].values()))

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
                grouped.setdefault((p.slice_id, p.source, p.shard_idx), []).append(p)
        for (slice_id, source, shard_idx), ptrs in sorted(grouped.items()):
            _src, shard = self._source_for_shard(slice_id, shard_idx)
            col = text_column or self.build_log.get("text_columns", {}).get(source, "text")
            path = f"{self._source_base(source)}/{shard['shard_path']}"
            # pointer row_idx is SLICE-global; row-group offsets are shard-local
            shard_start = sum(int(s["n_rows"]) for s in self._load_slice(slice_id)["shards"][:shard_idx])
            with fsspec.open(path, "rb") as fh:
                pf = pq.ParquetFile(fh)
                rg_sizes = shard.get("row_group_sizes") or _rg_sizes_from_footer(pf)
                if sum(rg_sizes) != shard.get("n_rows", sum(rg_sizes)):
                    rg_sizes = _rg_sizes_from_footer(pf)   # manifest drift -> trust the footer
                pos_of = {p.row_idx: p for p in ptrs}
                offset = 0
                for rg in range(len(rg_sizes)):
                    lo, hi = offset, offset + rg_sizes[rg]          # shard-local bounds
                    local_rows = sorted(q.row_idx - shard_start for q in ptrs
                                        if lo <= q.row_idx - shard_start < hi)
                    offset = hi
                    if not local_rows:
                        continue
                    tbl = pf.read_row_group(rg, columns=[col])
                    arr = tbl.column(col).to_pylist()
                    for local in local_rows:
                        yield {"text": arr[local - lo], "pointer": pos_of[shard_start + local]}

    def _source_base(self, source: str) -> str:
        pins = self.registry.get("source_base", {})
        return pins.get(source, f"hf://datasets/{source}")


# ------------------------------------------------------------------- helpers

def _read_u8(path: str) -> np.ndarray:
    raw = zstd.ZstdDecompressor().decompress(open(path, "rb").read())
    return np.frombuffer(raw, dtype=np.uint8)


def _rg_sizes_from_footer(pf) -> list[int]:
    return [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]


def _shard_for_row(shards: list[dict], row_idx: int) -> int:
    """Find the shard manifest index that owns global row_idx (cumulative n_rows)."""
    start = 0
    for i, sh in enumerate(shards):
        n = sh["n_rows"]
        if start <= row_idx < start + n:
            return i
        start += n
    raise IndexError(f"row_idx {row_idx} beyond shards ({start} rows total)")


def offset_of(rg_sizes: list[int], rg: int) -> int:
    return sum(rg_sizes[:rg])


def _single_source_repo(registry: dict, slice_id: str) -> str:
    sl = next(s for s in registry["slices"] if s["id"] == slice_id)
    src = sl.get("source") or (sl.get("sources") or [{}])[0]
    return src.get("repo", "")


def nesting_violations(view_small: dict[str, list[Pointer]],
                       view_large: dict[str, list[Pointer]]) -> list[str]:
    """Gate G4 helper: report slices where the smaller level is not a subset of the larger."""
    bad = []
    for sid, small in view_small.items():
        a = {(p.source, p.row_idx) for p in small}
        b = {(p.source, p.row_idx) for p in view_large[sid]}
        if not a <= b:
            bad.append(sid)
    return bad
