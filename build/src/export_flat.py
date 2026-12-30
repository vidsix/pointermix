"""Optional flat export — derive (level, source, shard_idx, row_idx, score, weight) parquet
from the pointer files, for users who prefer a flat schema. Not shipped by default."""

from __future__ import annotations

import argparse
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from loader import PointerMix  # noqa: E402


def export_flat(bundle: str, level: str, out_path: str, batch_rows: int = 200_000) -> None:
    """Stream the level's pointers (via loader.iter_level, O(shard) memory) into a flat
    parquet, so billion-row keep-sets export without materializing Pointer lists."""
    pm = PointerMix(bundle)
    writer, n = None, 0
    buf = {k: [] for k in ("level", "slice", "source", "shard_idx", "row_idx", "score", "weight")}
    for sid in (s["id"] for s in pm.registry["slices"]):
        for p in pm.iter_level(level, sid):
            buf["level"].append(level); buf["slice"].append(sid); buf["source"].append(p.source)
            buf["shard_idx"].append(p.shard_idx); buf["row_idx"].append(p.row_idx)
            buf["score"].append(p.score); buf["weight"].append(p.weight)
            if len(buf["level"]) >= batch_rows:
                t = pa.table(buf)
                writer = writer or pq.ParquetWriter(out_path, t.schema)
                writer.write_table(t)
                n += len(buf["level"])
                buf = {k: [] for k in buf}
    if buf["level"]:
        t = pa.table(buf)
        writer = writer or pq.ParquetWriter(out_path, t.schema)
        writer.write_table(t)
        n += len(buf["level"])
    if writer:
        writer.close()
    print(f"wrote {n:,} flat pointers -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--level", choices=["L1", "L2", "L3"], default="L3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    export_flat(a.bundle, a.level, a.out)
