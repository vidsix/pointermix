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


def export_flat(bundle: str, level: str, out_path: str) -> None:
    pm = PointerMix(bundle)
    view = pm.realize(level)
    rows = [{"level": level, "slice": sid, "source": p.source, "shard_idx": p.shard_idx,
             "row_idx": p.row_idx, "score": p.score, "weight": p.weight}
            for sid, ptrs in view.items() for p in ptrs]
    t = pa.table({k: [r[k] for r in rows] for k in rows[0]})
    pq.write_table(t, out_path)
    print(f"wrote {len(rows):,} flat pointers -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--level", choices=["L1", "L2", "L3"], default="L3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    export_flat(a.bundle, a.level, a.out)
