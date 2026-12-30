"""Parquet footer utilities — schema pin + row-group maps over HTTP range requests.

Never downloads file bodies: fsspec's HTTP implementation issues ranged reads, so
pyarrow footer/statistics access pulls only the tail bytes of each object.
"""

from __future__ import annotations

import hashlib
import json
import time

import fsspec
import pyarrow.parquet as pq


def footer_info(repo: str, path: str, retries: int = 6) -> dict:
    """Schema names, n_rows, per-row-group sizes, byte size — metadata only.

    Accepts a repo-relative path (resolved against hf://datasets/<repo>) or a full
    https URL (datasets-server parquet URLs). Never reads data pages. HF rate-limit
    (429) / transient errors are retried with backoff — pass 3 pings ~31.5k shards.
    """
    url = path if path.startswith("http") else f"hf://datasets/{repo}/{path}"
    for attempt in range(retries):
        try:
            return _footer_info(url, path)
        except Exception as e:  # noqa: BLE001 — retried; the caller counts failures
            if attempt == retries - 1 or "404" in str(e) or "Not Found" in str(e):
                raise
            time.sleep(min(60, 3 * 2 ** attempt))


def _footer_info(url: str, path: str) -> dict:
    with fsspec.open(url, "rb") as f:
        size = f.size()
        pf = pq.ParquetFile(f)
        md = pf.metadata
        return {
            "path": path,
            "n_rows": md.num_rows,
            "n_cols": md.num_columns,
            "columns": [md.schema.column(i).name for i in range(md.num_columns)],
            "row_group_sizes": [md.row_group(i).num_rows for i in range(md.num_row_groups)],
            "bytes": int(size),
        }


def schema_hash(info: dict) -> str:
    """Stable hash of the column list — the pass-0 pin (hard abort on mismatch)."""
    return hashlib.sha256(json.dumps(info["columns"]).encode()).hexdigest()[:16]


def null_counts(repo: str, path: str) -> dict:
    """Per-column null counts from row-group statistics (no data pages read)."""
    url = path if path.startswith("http") else f"hf://datasets/{repo}/{path}"
    with fsspec.open(url, "rb") as f:
        pf = pq.ParquetFile(f)
        md = pf.metadata
        out: dict[str, int] = {}
        for c in range(md.num_columns):
            col = md.schema.column(c).name
            n_null = 0
            for rg in range(md.num_row_groups):
                try:
                    n_null += md.row_group(rg).column(c).statistics.null_count or 0
                except Exception:
                    break
            if n_null:
                out[col] = n_null
        return out
