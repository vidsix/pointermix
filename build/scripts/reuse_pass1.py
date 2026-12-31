"""Reuse a byte-identical pass-1 chunk artifact from a previous run (fail-safe).

Run #16 scanned 218/218 chunks for the first time, but its emit (code) job died on
'parquet rows 164002 != sidecar 8774539': POP_ONLY had filtered stack-v3 rows at
scan time while the sidecar kept the unfiltered counts. Re-scanning all 218 chunks
(~4.5h) to replace 20 would be waste, so a new run reuses every chunk whose
artifact in the previous run passes the integrity check and re-scans the rest
(the POP_ONLY-filtered stack-v3 chunks FAIL the check and are re-scanned full).

Fail-safe contract: ANY error or failed check prints a warning and reports hit=0,
so the normal scan step runs. Reuse can only save time, never break a build.

Usage (from the scan job, after pip install):
  python build/scripts/reuse_pass1.py --prev-run "$PMX_PREV_RUN" \
      --chunk "${{ matrix.slice-chunk }}" --out pass1/
Writes 'hit=1' or 'hit=0' to $GITHUB_OUTPUT (step id: reuse).
"""

import argparse
import json
import os
import sys
import tempfile
import zipfile

import requests


def log(msg: str) -> None:
    print(f"[reuse] {msg}", flush=True)


def set_output(hit: int) -> None:
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"hit={hit}\n")


def find_artifact(sess, repo: str, prev_run: str, name: str):
    for page in range(1, 8):
        r = sess.get(f"https://api.github.com/repos/{repo}/actions/runs/{prev_run}/artifacts",
                     params={"per_page": 100, "page": page}, timeout=30)
        r.raise_for_status()
        arts = r.json().get("artifacts", [])
        for a in arts:
            if a["name"] == name and not a.get("expired"):
                return a
        if len(arts) < 100:
            break
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prev-run", required=True)
    ap.add_argument("--chunk", required=True, help="chunk id, e.g. all#fineweb_2#0107")
    ap.add_argument("--out", default="pass1/")
    a = ap.parse_args()

    if not a.prev_run.strip():
        set_output(0)
        return 0
    repo = os.environ.get("GITHUB_REPOSITORY", "vidsix/pointermix")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        log("no token in env; scanning fresh")
        set_output(0)
        return 0
    sess = requests.Session()
    sess.headers["Authorization"] = f"Bearer {token}"
    sess.headers["Accept"] = "application/vnd.github+json"

    name = f"pass1-{a.chunk}"
    slug = a.chunk.replace("#", "_")
    parquet_name, sidecar_name = f"{slug}.parquet", f"{slug}_shards.json"
    try:
        import pyarrow.parquet as pq

        art = find_artifact(sess, repo, a.prev_run, name)
        if art is None:
            log(f"{name} not found in run {a.prev_run}; scanning fresh")
            set_output(0)
            return 0
        log(f"downloading {name} ({art['size_in_bytes'] / 1e6:.1f} MB) from run {a.prev_run}")
        r = sess.get(art["archive_download_url"], timeout=600, stream=True)   # auth auto-stripped on redirect
        r.raise_for_status()
        with tempfile.TemporaryDirectory(prefix="pmx_reuse_") as tmp:
            zp = os.path.join(tmp, "a.zip")
            with open(zp, "wb") as f:
                for chunk in r.iter_content(16 * 1024 * 1024):
                    f.write(chunk)
            with zipfile.ZipFile(zp) as z:
                members = {os.path.basename(m): m for m in z.namelist() if not m.endswith("/")}
                if parquet_name not in members or sidecar_name not in members:
                    log(f"unexpected members {sorted(members)}; scanning fresh")
                    set_output(0)
                    return 0
                z.extract(members[parquet_name], tmp)
                z.extract(members[sidecar_name], tmp)
            pq_path = os.path.join(tmp, os.path.basename(members[parquet_name]))
            sc_path = os.path.join(tmp, os.path.basename(members[sidecar_name]))
            with open(sc_path) as f:
                side = json.load(f)
            n_side = sum(s["n_rows"] for s in side["shards"])
            n_pq = pq.ParquetFile(pq_path).metadata.num_rows
            flagged = [s["shard_path"] for s in side["shards"] if s.get("pop_filtered")]
            chunk_slug = a.chunk.split("#")[1] if "#" in a.chunk else a.chunk
            src_slug = (side.get("source") or "").split("/")[-1].replace("-", "_").replace(".", "_").lower()
            problems = []
            if flagged:
                problems.append(f"{len(flagged)} POP_ONLY-filtered shards (ordinals lost)")
            if n_side != n_pq:
                problems.append(f"sidecar rows {n_side} != parquet rows {n_pq}")
            if src_slug != chunk_slug:
                problems.append(f"sidecar source {side.get('source')!r} != chunk {a.chunk!r}")
            if problems:
                log(f"INTEGRITY CHECK FAILED for {name}: " + "; ".join(problems) + " -> scanning fresh")
                set_output(0)
                return 0
            os.makedirs(a.out, exist_ok=True)
            for p in (pq_path, sc_path):
                dst = os.path.join(a.out, os.path.basename(p))
                with open(p, "rb") as src, open(dst, "wb") as dstf:
                    dstf.write(src.read())
        log(f"REUSED {name}: {n_pq:,} rows over {len(side['shards'])} shards verified "
            f"({art['size_in_bytes'] / 1e6:.1f} MB)")
        set_output(1)
        return 0
    except Exception as e:  # noqa: BLE001 — fail-safe: any problem -> normal scan
        log(f"reuse failed ({type(e).__name__}: {e}); scanning fresh")
        set_output(0)
        return 0


if __name__ == "__main__":
    sys.exit(main())
