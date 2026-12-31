"""Pass-1 metadata scan — column projection only, chunked for the Actions job matrix.

CLI (invoked by build/workflows):
  plan mode   : python scan.py --plan pass0_manifest.json [--matrix-out matrix.json]
  chunk mode  : python scan.py --slice-chunk "<slice>#<source>#<NNN>" \
                          --plan-file pass1_plan.json --out pass1/
  smoke mode  : python scan.py --smoke   (one shard per representative source; prints IO stats)

IO design (v2, 2026-12-27 rewrite — the original fsspec path issued thousands of
tiny serial HTTP range GETs per shard into HF request-throttling; one real chunk
took 98 minutes). Now each shard is read through HTTPRangeFile:

  1. resolve the /resolve/ -> CDN redirect ONCE (one 1-byte range GET also
     yields the total size from Content-Range; no separate HEAD),
  2. pq.ParquetFile opens the file-like lazily: 2 GETs pull the footer,
  3. the parquet metadata is used to compute the exact byte ranges of the
     projected column chunks (text/content columns are never touched),
  4. ranges are coalesced (gaps <= 256 KiB merged) and fetched CONCURRENTLY
     (16 workers, per-thread sessions, Retry-After-aware backoff, redirect
     re-resolution on 403) into a sparse temp file,
  5. pf.read(columns=...) then serves entirely from the local temp file.

Any read the prefetch did not cover falls back to a lazy single-range GET
(correctness is guaranteed even if the prefetch plan misses a page; it just
costs one request). Per-shard stats (n GETs, bytes fetched, wall time) go to
stderr; stdout stays pure JSON in chunk mode.

POP_ONLY=true restricts stack-v3 scanning to stars>=5 repos (halves streamed
bytes). The chunk sidecar <chunk>_shards.json (per-shard n_rows / row_group
sizes / bytes taken from the parquet metadata itself) remains the authoritative
shard manifest consumed by pass-2 emit.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests

PROJECTION = {
    # v4.4 slim (2026-12-28): ONLY the columns the policies' apply() actually
    # consume. Cut vs v4.3: id/url (decon keys deferred to v4.5; ~80% of the
    # fetched bytes), unused score mirrors, stack-v3 'files' (file trees —
    # the single biggest column in the fleet), synth 'uuid', dclm language_id.
    # Kept: fw2 minhash_cluster_size (real re-hydration popularity curve),
    # finemath 'config' (3+/4+ band routing), token_count where measured
    # tokens/row feed the level sums.
    "web_quality": ["int_score", "token_count", "language_score"],
    "dclm": ["fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob"],
    "fineweb-2": ["language", "language_score", "minhash_cluster_size"],
    "finewiki": ["language"],
    "stack-v3": ["github_metadata", "num_files"],
    "stack-edu": ["score"],
    "nemotron-code": ["repo", "language"],
    "pdfs": ["language", "fw_edu_scores", "token_count"],
    "math": ["int_score", "score", "config"],
    "math_owm": ["date"],
    "synth": ["metadata"],
}

# chunk budget: chunks sized so a 10MB/s runner finishes well under the 6h job cap
CHUNK_BYTES = 40 * 1024**3 // 10   # ~40 min of streaming per chunk by default
MAX_MATRIX_JOBS = 240              # GitHub Actions caps job matrices at 256 -> keep headroom

_COALESCE_GAP = 256 * 1024          # merge prefetched ranges separated by <= 256 KiB
_FETCH_WORKERS = 56                 # concurrent range GETs during prefetch. v2.2-slim2
                                    # (2026-12-29): fineweb-2 shards interleave the text
                                    # column between ~500-row row groups, so every shard
                                    # costs ~12k range GETs regardless of projection.
                                    # At 8 workers that is ~30 min/shard and the big
                                    # language chunks hit the 6h GitHub job cap (run #12:
                                    # 16 chunks cancelled). Anonymous per-IP buckets +
                                    # Retry-After backoff absorb the higher fan-out.
_PACE_MIN = 0.015                  # min seconds between GET launches per job (66/s cap;
                                    # above the 56-worker steady rate so pacing never binds
                                    # and the old 33/s ceiling stops capping big shards)
_RETRIES = 15                      # wide curve: ride out runner-side 429 storms
_RETRY_CAP = 120.0                 # max per-try wait (seconds)
_JITTER_MAX = 40.0                 # job-start stagger: de-synchronize the fleet
_UA = "pointermix-scan/2.1-slim (+github-actions)"

_PACE_LOCK = threading.Lock()
_PACE_NEXT = 0.0


def _paced() -> None:
    """Global per-job GET launch pacing: spreads request pressure."""
    global _PACE_NEXT
    with _PACE_LOCK:
        now = time.monotonic()
        wait = _PACE_NEXT - now
        _PACE_NEXT = max(now, _PACE_NEXT) + _PACE_MIN
    if wait > 0:
        time.sleep(wait)


# --------------------------------------------------------------------------- #
# HTTP range file: redirect-resolved, retry-hardened, temp-file-backed
# --------------------------------------------------------------------------- #

_local = threading.local()


def _session() -> requests.Session:
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        h = {"User-Agent": _UA}
        # v2.2 (2026-12-28): anonymous by default. All 13 sources are public and
        # ungated, and every range request used to carry the SAME HF_TOKEN —
        # 20 concurrent chunks shared one account rate bucket and throttled
        # each other into 3h chunk runtimes (run #10 autopsy). Anonymous means
        # per-runner-IP limits instead of a shared token bucket. PMX_AUTH_FETCH=1
        # restores the old behavior for gated sources (none today).
        tok = (os.environ.get("PMX_AUTH_FETCH") and
               (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")))
        if tok:
            h["Authorization"] = f"Bearer {tok}"
        s.headers.update(h)
        _local.s = s
    return s


class HTTPRangeFile:
    """File-like over an HTTP URL with batched prefetch into a sparse temp file.

    Reads served from the temp file; anything not prefetched triggers one lazy
    range GET. 429s honor Retry-After; 403 re-resolves the signed CDN URL once.
    """

    def __init__(self, url: str):
        self._src = url
        self._url = url
        self._resolve()
        self.gets = 0
        self.bytes_fetched = 0
        self._spans: list[tuple[int, int]] = []   # sorted, disjoint, covered spans
        self.lazy = 0                            # reads served by a lazy GET (prefetch miss)
        self.lazy_samples: list[tuple[int, int]] = []   # first misses, for IO diagnostics
        self._lock = threading.Lock()
        self._closed = False
        self._pos = 0
        fd, path = tempfile.mkstemp(prefix="pmx_", suffix=".part")
        self._fd = fd
        self._tmp = path

    # -- network ------------------------------------------------------------
    def _resolve(self):
        """One 1-byte range GET: follows the redirect, yields size + final URL."""
        _paced()
        r = _request_with_retry(
            lambda: _session().get(self._src, headers={"Range": "bytes=0-0"},
                                   timeout=60, allow_redirects=True))
        cr = r.headers.get("Content-Range", "")
        if r.status_code == 206 and "/" in cr:
            self._size = int(cr.rsplit("/", 1)[1])
        else:
            self._size = int(r.headers.get("Content-Length", len(r.content)))
        self._url = r.url

    def _fetch(self, start: int, end: int) -> bytes:
        """GET [start, end) with retries; writes into the temp file + span list."""
        end = min(end, self._size)
        if start >= end:
            return b""
        url_state = {"url": self._url}
        def do():
            _paced()
            r = _session().get(url_state["url"], headers={"Range": f"bytes={start}-{end - 1}"},
                               timeout=180, allow_redirects=True)
            if r.status_code == 403:
                self._resolve()
                url_state["url"] = self._url
                raise _Retry()
            if r.status_code >= 500 or r.status_code == 429:
                raise _Retry(r.headers.get("Retry-After"))
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code} for range {start}-{end}")
            if r.status_code == 200:            # server ignored Range: slice
                body = r.content[start:end]
            else:
                want = end - start
                body = r.content
                if len(body) < want:
                    raise RuntimeError(f"short read {len(body)} < {want} at {start}")
            return body
        body = _retry_call(do, what=f"range {start}-{end}")
        with self._lock:
            os.pwrite(self._fd, body, start)
            self._spans = _merge_span(self._spans, start, end)
            self.gets += 1
            self.bytes_fetched += len(body)
        return body

    def prefetch(self, ranges: list[tuple[int, int]], workers: int = _FETCH_WORKERS) -> None:
        """Coalesce ranges and fetch them concurrently."""
        spans = _coalesce([(s, e) for s, e in ranges if e > s], gap=_COALESCE_GAP)
        if not spans:
            return
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(lambda se: self._fetch(*se), spans))
        print(f"  prefetch: {len(spans)} GETs, "
              f"{self.bytes_fetched / 1e6:.1f} MB, {time.time() - t0:.1f}s",
              file=sys.stderr, flush=True)

    # -- file protocol ------------------------------------------------------
    def _read_at(self, start: int, length: int) -> bytes:
        end = min(start + length, self._size)
        if start >= end:
            return b""
        if not _covered(self._spans, start, end):
            self.lazy += 1
            if len(self.lazy_samples) < 24:
                self.lazy_samples.append((start, end))
            self._fetch(start, end)
        return os.pread(self._fd, end - start, start)

    def read(self, size: int = -1) -> bytes:
        if self._closed:
            raise ValueError("read of closed file")
        if size is None or size < 0:
            size = self._size - self._pos
        size = max(0, min(size, self._size - self._pos))
        data = self._read_at(self._pos, size)
        self._pos += size
        return data

    read1 = read

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        elif whence == 2:
            self._pos = self._size + offset
        else:
            raise ValueError(f"bad whence {whence}")
        return self._pos

    def tell(self) -> int:
        return self._pos

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                os.close(self._fd)
                os.remove(self._tmp)
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Retry(Exception):
    def __init__(self, retry_after=None):
        super().__init__(retry_after)
        self.retry_after = retry_after


def _request_with_retry(fn, tries: int = _RETRIES):
    last = None
    for i in range(tries):
        try:
            return fn()
        except _Retry as e:
            ra = e.retry_after
            wait = max(2.0 * (2 ** min(i, 5)), 5.0)
            if ra:
                try:
                    wait = max(wait, float(ra))
                except (TypeError, ValueError):
                    pass
            time.sleep(min(wait, _RETRY_CAP))
        except requests.RequestException as e:   # timeouts / conn resets
            last = e
            time.sleep(min(2.0 * (2 ** min(i, 5)), _RETRY_CAP))
    raise RuntimeError(f"exhausted {tries} retries: {last or 'HTTP 429/5xx'}")


def _retry_call(fn, what: str):
    return _request_with_retry(fn)


def _covered(spans: list[tuple[int, int]], start: int, end: int) -> bool:
    import bisect
    i = bisect.bisect_right(spans, (start, float("inf"))) - 1
    if i < 0:
        return False
    s, e = spans[i]
    return s <= start and end <= e


def _merge_span(spans: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    """Insert [start, end) into the sorted disjoint span list."""
    import bisect
    spans = list(spans)
    bisect.insort(spans, (start, end))
    out = [spans[0]]
    for s, e in spans[1:]:
        ls, le = out[-1]
        if s <= le:
            out[-1] = (ls, max(le, e))
        else:
            out.append((s, e))
    return out


def _coalesce(ranges: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    """Sort ranges and merge pairs separated by <= gap bytes."""
    rs = sorted((s, e) for s, e in ranges if e > s)
    out: list[tuple[int, int]] = []
    for s, e in rs:
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


# --------------------------------------------------------------------------- #
# scanning
# --------------------------------------------------------------------------- #

def _pack_repo(repo: str, shards: list[tuple[str, int]], target_bytes: int,
               max_chunks: int) -> list[dict]:
    """Greedy per-repo packing into at most max_chunks chunks of ~target_bytes."""
    chunks, cur, cur_bytes, num = [], [], 0, 0
    for p, b in shards:
        if cur_bytes + b > target_bytes and cur and num < max_chunks - 1:
            chunks.append({"id": f"all#{_slug(repo)}#{num:04d}", "repo": repo,
                           "shards": cur, "bytes": cur_bytes})
            cur, cur_bytes, num = [], 0, num + 1
        cur.append(p)
        cur_bytes += b
    if cur:
        chunks.append({"id": f"all#{_slug(repo)}#{num:04d}", "repo": repo,
                       "shards": cur, "bytes": cur_bytes})
    return chunks


def _real_sizes(repo: str, paths: list[str], entry_sizes: dict) -> dict[str, int]:
    """Path -> true byte size. Manifest sizes are often absent (hf_api tree
    path) or keyed by basename (datasets-server fallback); unknown sizes would
    make the planner assume 250 MB/shard while real shards are ~2 GB, and a
    mis-sized last chunk could swallow thousands of shards (live 2026-12-27:
    a 6 TB single-chunk near-miss). Real sizes come from the repo tree (1
    paginated listing per repo, ~1-10 API calls)."""
    known: dict[str, int] = {}
    unknown = []
    for p in paths:
        b = entry_sizes.get(p.split("/")[-1], entry_sizes.get(p, 0))
        try:
            b = int(b)
        except (TypeError, ValueError):
            b = 0
        known[p] = b
        if b <= 0 and not p.startswith(("refs%2Fconvert", "refs/convert")):
            unknown.append(p)
    if unknown:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        tree = {}
        for info in api.list_repo_tree(repo, repo_type="dataset", recursive=True):
            sz = getattr(info, "size", None)
            if sz is not None:
                tree[info.path] = int(sz)
        for p in unknown:
            known[p] = tree.get(p, 250 * 1024**2)
    return known


def plan_chunks(manifest_path: str) -> list[str]:
    """Split each repo's shard tree into scan chunks; returns chunk ids.

    Chunks are packed per-repo (projection is repo-keyed) at a byte target
    computed from REAL file sizes so the natural chunk count fits the GitHub
    matrix cap (240). The 2026-12-27 live incident: the manifest shipped no
    sizes, the planner assumed 250 MB/shard, real shards were ~2 GB, and the
    last chunk per repo swallowed everything remaining (a ~6 TB single chunk).
    With real sizes the target lands at total/240 (~tens of GB), chunks are
    uniform, and the cap assert guarantees <= 240 jobs.
    """
    with open(manifest_path) as f:
        manifest = json.load(f)
    repos = []
    total_known = 0
    for repo, entry in manifest.get("repos", {}).items():
        paths = entry.get("paths", [])
        sizes = _real_sizes(repo, paths, entry.get("bytes_by_path", {}))
        shards = [(p, sizes.get(p, 250 * 1024**2)) for p in paths]
        total_known += sum(b for _, b in shards)
        repos.append((repo, shards))

    # target chosen so the natural per-repo packing fits the matrix cap
    target = max(CHUNK_BYTES, total_known / MAX_MATRIX_JOBS)
    for _ in range(8):
        chunks = []
        for repo, shards in repos:
            chunks.extend(_pack_repo(repo, shards, target, 10**9))
        if len(chunks) <= MAX_MATRIX_JOBS:
            break
        target *= 1.15          # too many chunks: grow the target, repack
    assert len(chunks) <= MAX_MATRIX_JOBS, f"matrix cap exceeded: {len(chunks)}"
    # stdout of --plan mode MUST stay pure JSON: the workflow captures it into
    # GITHUB_OUTPUT ("matrix=$(...)"), and any extra line breaks the parser
    # (live 2026-12-27: an info print made plan fail with "Invalid format")
    total_chunk_bytes = sum(c["bytes"] for c in chunks)
    print(f"plan: {len(chunks)} chunks over {total_known / 1e12:.2f} TB real bytes "
          f"(target {target / 1e9:.1f} GB/chunk, largest chunk "
          f"{max(c['bytes'] for c in chunks) / 1e9:.1f} GB, "
          f"{sum(len(c['shards']) for c in chunks)} shards)", file=sys.stderr)
    return _write_plan(chunks)


def _write_plan(chunks: list[dict]) -> list[str]:
    with open("pass1_plan.json", "w") as f:
        json.dump({"chunks": chunks}, f, indent=1)
    return [c["id"] for c in chunks]


def _slug(repo: str) -> str:
    return repo.split("/")[-1].replace("-", "_").replace(".", "_").lower()


def _column_ranges(md, avail: set[str]) -> list[tuple[int, int]]:
    """Byte ranges of every column chunk whose top-level field is projected.

    v2.1-slim3 (2026-12-29): file_offset is NOT trusted. Many writers leave it
    at 0 (or stale), and min(file_offset, page offsets) then yields start=0 —
    the prefetch pulled ~8 MB of TEXT from the file head per shard while every
    real projected page fell through to a serialized lazy GET (fineweb-2: ~12k
    lazy GETs/shard, ~30 min/shard, 16 chunks dead at the 6h job cap in run
    #12/#13). Only page offsets (absolute, spec-reliable) are used; a chunk
    with no page offsets is skipped (empty chunk)."""
    ranges = []
    for rg in range(md.num_row_groups):
        rg_md = md.row_group(rg)
        for ci in range(rg_md.num_columns):
            col = rg_md.column(ci)
            root = col.path_in_schema.split(".")[0]
            if root not in avail:
                continue
            offs = [o for o in (col.dictionary_page_offset, col.data_page_offset)
                    if o is not None]
            if not offs:
                continue
            start = min(offs)
            ranges.append((start, start + col.total_compressed_size))
    return ranges


_CONV_CACHE: dict[str, list[str]] = {}


def _flatten_urls(x) -> list[str]:
    """Recursively collect every URL string from any nesting shape."""
    out: list[str] = []
    if isinstance(x, str):
        if x.startswith("http"):
            out.append(x)
    elif isinstance(x, list):
        for v in x:
            out += _flatten_urls(v)
    elif isinstance(x, dict):
        for v in x.values():
            out += _flatten_urls(v)
    return out


def _converter_urls(repo: str) -> list[str]:
    """Parquet conversion URLs for a repo served by datasets-server (1 GET).

    Handles all observed response shapes: {"url": [...]}, flat
    {"config/split": [...]}, and nested {"config": {"split": [...]}} (the
    live DCLM shape, 2026-12-27)."""
    if repo not in _CONV_CACHE:
        _paced()
        r = _request_with_retry(
            lambda: _session().get(f"https://huggingface.co/api/datasets/{repo}/parquet",
                                   timeout=60, allow_redirects=True))
        j = r.json()
        urls = _flatten_urls(j.get("url") or j) if isinstance(j, dict) else _flatten_urls(j)
        if not urls:
            raise RuntimeError(f"no parquet conversion for {repo}: {str(j)[:200]}")
        _CONV_CACHE[repo] = urls
    return _CONV_CACHE[repo]


def _shard_url(repo: str, path: str) -> str:
    """Download URL for one shard. Converter paths (refs%2Fconvert%2Fparquet/...,
    e.g. DCLM partial-train — the repo's native format is jsonl.zst, only the
    datasets-server conversion is parquet) map onto the converter endpoint by
    ordinal; repo files go through the standard /resolve/ path."""
    if path.startswith(("refs%2Fconvert%2Fparquet", "refs/convert/parquet")):
        urls = _converter_urls(repo)
        m = re.search(r"(\d+)", path.rsplit("/", 1)[-1])
        idx = int(m.group(1)) if m else 0
        idx = min(idx, len(urls) - 1)
        return urls[idx]
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def scan_chunk(source_repo: str, shard_paths: list[str], projection: str,
               out_path: str, pop_only: bool = False) -> dict:
    """Column-projection scan of one chunk; writes chunk parquet + shard sidecar."""
    cols = PROJECTION[projection]
    tables, sidecar = [], []
    n_rows = 0
    t_start = time.time()
    for p in shard_paths:
        t0 = time.time()
        f = HTTPRangeFile(_shard_url(source_repo, p))
        try:
            pf = pq.ParquetFile(f)
            avail = [c for c in cols if c in pf.schema_arrow.names]
            md = pf.metadata
            f.prefetch(_column_ranges(md, set(avail)))
            tbl = pf.read(columns=avail) if avail else pa.table(
                {"_rows": pa.array(np.zeros(md.num_rows, dtype=np.uint8))})   # row-count carrier
            entry = {"shard_path": p, "n_rows": md.num_rows,
                     "row_group_sizes": [md.row_group(i).num_rows
                                         for i in range(md.num_row_groups)],
                     "bytes": f._size}
            if pop_only and projection == "stack-v3":
                import pyarrow.compute as pc
                gm = tbl.column("github_metadata")
                stars = None
                if "github_metadata" in tbl.column_names and pa.types.is_struct(gm.type) \
                        and any(f.name == "stars" for f in gm.type):
                    stars = pc.struct_field(gm.combine_chunks(), "stars")
                if stars is not None:
                    tbl = tbl.filter(pc.greater(pc.fill_null(stars, 0), 5))
                # POP_ONLY drops rows BEFORE the chunk parquet is written: the surviving rows'
                # source ordinals are lost, so such a chunk can never emit pointers. The sidecar
                # records the POST-filter count (parquet == sidecar) and flags the chunk; emit.py
                # refuses flagged chunks loudly instead of building wrong pointers (run #16
                # emit(code) died on 'parquet rows 164002 != sidecar 8774539').
                if tbl.num_rows != md.num_rows:
                    entry["pop_filtered"] = True
                    entry["source_n_rows"] = md.num_rows
                    entry["n_rows"] = tbl.num_rows
            sidecar.append(entry)
            n_rows += tbl.num_rows
            tables.append(tbl)
            print(f"  shard {p.split('/')[-1][:60]:60s} rows={md.num_rows:>9,} "
                  f"GETs={f.gets:>5} (lazy {f.lazy:>5}) MB={f.bytes_fetched / 1e6:7.1f} "
                  f"t={time.time() - t0:6.1f}s", file=sys.stderr, flush=True)
        finally:
            f.close()
    out = _concat_canonical(tables)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pq.write_table(out, out_path)
    sc_path = out_path.replace(".parquet", "_shards.json")
    with open(sc_path, "w") as fo:
        json.dump({"source": source_repo, "projection": projection, "shards": sidecar,
                   "rows_read": n_rows}, fo, indent=1)
    print(f"chunk done in {time.time() - t_start:.1f}s "
          f"({len(shard_paths)} shards, {n_rows:,} rows)", file=sys.stderr)
    return {"out": out_path, "rows": int(n_rows), "projection": projection,
            "sidecar": sc_path}


def _canon_column(col, ref_type):
    """Cast one column to the reference type, tolerating the cross-shard diffs
    seen in the wild (2026-12-29, run #14): dictionary<string> vs plain string,
    large_string vs string, int32 vs int64, and list<element: T> vs
    list<item: T> (child-field-name diff from different parquet writers)."""
    import pyarrow.compute as pc
    if col.type == ref_type:
        return col
    try:
        return pc.cast(col, ref_type)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, ValueError):
        pass
    src, dst = col.type, ref_type
    if pa.types.is_list(src) and pa.types.is_list(dst) and col.null_count == 0:
        arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
        flat = arr.flatten()
        vals = pc.cast(flat, dst.value_type) if flat.type != dst.value_type else flat
        return pa.ListArray.from_arrays(arr.offsets, vals, type=dst)
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    return pa.array(arr.to_pylist(), type=ref_type)


def _concat_canonical(tables):
    """Concat shard tables, canonicalizing each to the FIRST shard's schema.

    fineweb-2 and finepdfs shards come from per-language files written by
    different writers: the same projected column can be string in one shard
    and dictionary<string> in the next, or list<element: double> vs
    list<item: double>. Plain pa.concat_tables dies with ArrowInvalid at the
    first differing shard (37 chunks lost in run #14: 3 fineweb_2 + 14
    finepdfs + 20 stack-v3, the latter a ChunkedArray.field bug)."""
    if len(tables) == 1:
        return tables[0]
    ref = tables[0].schema
    out = []
    for t in tables:
        if t.schema == ref:
            out.append(t)
            continue
        cols = {}
        for f in ref:
            if f.name in t.column_names:
                cols[f.name] = _canon_column(t.column(f.name), f.type)
            else:
                cols[f.name] = pa.nulls(t.num_rows, f.type)
        out.append(pa.table(cols, schema=ref))
    return pa.concat_tables(out)


SMOKE_REPOS = [
    ("HuggingFaceFW/fineweb-edu", "web_quality"),
    ("HuggingFaceFW/fineweb-2", "fineweb-2"),
    ("HuggingFaceCode/stack-v3-train", "stack-v3"),
    ("HuggingFaceFW/finepdfs", "pdfs"),
    ("mlfoundations/dclm-baseline-1.0", "dclm"),   # converter-URL path
]


def smoke() -> int:
    """One shard per representative source through the new IO path."""
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    failures = 0
    for repo, proj in SMOKE_REPOS:
        try:
            if proj == "dclm":
                # native repo is jsonl.zst; the parquet conversion is served by
                # datasets-server — validate that URL path directly
                url = _converter_urls(repo)[0]
                shard = url.rsplit("/", 1)[-1]
            else:
                files = [p for p in api.list_repo_files(repo_id=repo, repo_type="dataset")
                         if p.endswith(".parquet")]
                if not files:
                    print(f"SMOKE {repo}: NO PARQUET FILES FOUND", file=sys.stderr)
                    failures += 1
                    continue
                cand = sorted(files)[:50]
                try:
                    info = api.get_paths_info(repo_id=repo, paths=cand, repo_type="dataset")
                    shard = max(zip(cand, [(i.size or 0) for i in info]),
                                key=lambda t: t[1])[0]
                except Exception:
                    shard = cand[0]
                url = _shard_url(repo, shard)
            t0 = time.time()
            f = HTTPRangeFile(url)
            pf = pq.ParquetFile(f)
            cols = PROJECTION[proj]
            avail = [c for c in cols if c in pf.schema_arrow.names]
            md = pf.metadata
            f.prefetch(_column_ranges(md, set(avail)))
            tbl = pf.read(columns=avail)
            rows = tbl.num_rows
            f.close()
            print(f"SMOKE MISS {repo}: lazy={f.lazy} of GETs={f.gets} "
                  f"samples={f.lazy_samples[:8]}", file=sys.stderr, flush=True)
            print(f"SMOKE OK {repo}: shard={shard.split('/')[-1][:48]} rows={rows:,} "
                  f"cols={avail} GETs={f.gets} MB={f.bytes_fetched / 1e6:.1f} "
                  f"t={time.time() - t0:.1f}s", file=sys.stderr, flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"SMOKE FAIL {repo}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            failures += 1
    print(f"SMOKE RESULT: {'ALL OK' if failures == 0 else f'{failures} FAILURES'}",
          file=sys.stderr)
    return 1 if failures else 0


def main() -> None:
    ap = argparse.ArgumentParser(description="PointerMix pass-1 metadata scan")
    ap.add_argument("--plan", default=None, help="manifest path -> emits pass1_plan.json + prints matrix")
    ap.add_argument("--matrix-out", default=None, help="optional JSON file for the matrix list")
    ap.add_argument("--slice-chunk", default=None, help="chunk id from the plan")
    ap.add_argument("--plan-file", default="pass1_plan.json", help="plan file (chunk mode)")
    ap.add_argument("--out", default="pass1/", help="output dir for chunk artifacts")
    ap.add_argument("--smoke", action="store_true", help="one-shard live IO validation")
    a = ap.parse_args()

    if a.smoke:
        raise SystemExit(smoke())

    if a.plan:
        ids = plan_chunks(a.plan)
        print(json.dumps(ids))
        if a.matrix_out:
            with open(a.matrix_out, "w") as f:
                json.dump(ids, f)
        return

    if not a.slice_chunk:
        ap.error("either --plan, --smoke or --slice-chunk is required")

    # fleet cold-start stagger: de-synchronize the opening prefetch burst of
    # the 20 concurrent scan jobs (a synchronized burst triggered a ~10-min
    # 429 storm per job on 2026-12-27; the stagger + pacing removed it)
    time.sleep(random.uniform(0, _JITTER_MAX))

    with open(a.plan_file) as f:
        plan = json.load(f)
    chunk = next((c for c in plan["chunks"] if c["id"] == a.slice_chunk), None)
    if chunk is None:
        raise SystemExit(f"chunk {a.slice_chunk!r} not found in {a.plan_file}")
    # map repo -> projection profile (single-profile-per-repo in the reference plan)
    PROJECTION_BY_REPO = {
        "HuggingFaceFW/fineweb-edu": "web_quality",
        "mlfoundations/dclm-baseline-1.0": "dclm",
        "HuggingFaceFW/fineweb-2": "fineweb-2",
        "HuggingFaceFW/finewiki": "finewiki",
        "HuggingFaceFW/finepdfs-edu": "pdfs",
        "HuggingFaceFW/finepdfs": "pdfs",
        "HuggingFaceTB/stack-edu": "stack-edu",
        "HuggingFaceCode/stack-v3-train": "stack-v3",
        "nvidia/Nemotron-Pretraining-Code-v3": "nemotron-code",
        "IFM/MegaMath": "math",
        "HuggingFaceTB/finemath": "math",
        "open-web-math/open-web-math": "math_owm",
        "nvidia/Nemotron-Pretraining-Specialized-v1": "synth",
    }
    proj = PROJECTION_BY_REPO.get(chunk["repo"], "pdfs")
    out_path = os.path.join(a.out, a.slice_chunk.replace("#", "_") + ".parquet")
    res = scan_chunk(chunk["repo"], chunk["shards"], proj, out_path,
                     pop_only=os.environ.get("POP_ONLY", "").lower() in ("1", "true", "yes"))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
