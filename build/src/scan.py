"""Pass-1 metadata scan — column projection only, chunked for the Actions job matrix.

CLI (invoked by build/workflows):
  plan mode   : python scan.py --plan pass0_manifest.json [--matrix-out matrix.json]
  chunk mode  : python scan.py --slice-chunk "<slice>#<source>#<NNN>" \
                          --plan-file pass1_plan.json --out pass1/

Per chunk: open the source shards listed in the plan, read ONLY the policy columns
(leaf projection for stack-v3 nested fields), write a chunk parquet artifact PLUS a
sidecar <chunk>_shards.json (per-shard n_rows / row_group_sizes / bytes taken from
the parquet metadata itself — free at read time) that pass-2 emit consumes as the
authoritative shard manifest. POP_ONLY=true restricts stack-v3 scanning to stars>=5
repos (halves streamed bytes). Text/content columns are NEVER projected.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

PROJECTION = {
    "web_quality": ["id", "url", "int_score", "score", "language_score", "token_count"],
    "dclm": ["url", "fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob",
             "language_id_whole_page_fasttext"],
    "fineweb-2": ["id", "language", "language_score", "minhash_cluster_size"],
    "finewiki": ["id", "language"],
    "stack-v3": ["github_metadata", "num_files", "files"],
    "stack-edu": ["score"],                     # 'url' absent live-verified 2026-12-26
    "nemotron-code": ["repo", "rel_path", "language"],  # live-verified feature names
    "pdfs": ["id", "url", "language", "fw_edu_scores", "token_count"],
    "math": ["id", "url", "int_score", "score", "config", "label"],   # intersected with each shard's footer schema
    "math_owm": ["url", "date"],               # open-web-math: no score column (row-order prefix)
    "synth": ["metadata", "uuid"],
}

# chunk budget: chunks sized so a 10MB/s runner finishes well under the 6h job cap
CHUNK_BYTES = 40 * 1024**3 // 10   # ~40 min of streaming per chunk by default
MAX_MATRIX_JOBS = 240              # GitHub Actions caps job matrices at 256 -> keep headroom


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


def plan_chunks(manifest_path: str) -> list[str]:
    """Split each repo's shard tree into scan chunks; returns chunk ids.

    Fine-grained ~CHUNK_BYTES packing first (best resume granularity). If the
    resulting count exceeds MAX_MATRIX_JOBS the plan is re-packed into at most
    MAX_MATRIX_JOBS chunks balanced by bytes (per-repo contiguous, projection is
    repo-keyed) — the live 2026-12-27 case: 1,976 fine chunks -> GitHub rejected
    the matrix (hard cap 256) and the run failed after plan; the cap keeps the
    wall-clock in the same 6-8h envelope at 20 concurrent free runners.
    """
    with open(manifest_path) as f:
        manifest = json.load(f)
    repos = []
    for repo, entry in manifest.get("repos", {}).items():
        sizes = entry.get("bytes_by_path", {})
        shards = []
        for p in entry.get("paths", []):
            # sizes are keyed by basename in the datasets-server fallback; the
            # hf_api path ships no sizes -> ~250MB default per shard
            b = int(sizes.get(p.split("/")[-1], sizes.get(p, 250 * 1024**2)))
            shards.append((p, b))
        repos.append((repo, shards))

    fine = []
    for repo, shards in repos:
        fine.extend(_pack_repo(repo, shards, CHUNK_BYTES, 10**9))
    if len(fine) <= MAX_MATRIX_JOBS:
        return _write_plan(fine)

    total = sum(b for _, sh in repos for _, b in sh)
    alloc = [max(1, round(MAX_MATRIX_JOBS * sum(b for _, b in sh) / total))
             for _, sh in repos]
    while sum(alloc) > MAX_MATRIX_JOBS:  # per-repo rounding overshoot guard
        i = max(range(len(alloc)), key=lambda k: alloc[k])
        alloc[i] = max(1, alloc[i] - 1)
    chunks = []
    for (repo, shards), n in zip(repos, alloc):
        target = max(1, sum(b for _, b in shards) // n)
        chunks.extend(_pack_repo(repo, shards, target, n))
    assert len(chunks) <= MAX_MATRIX_JOBS, f"matrix cap exceeded: {len(chunks)}"
    # stdout of --plan mode MUST stay pure JSON: the workflow captures it into
    # GITHUB_OUTPUT ("matrix=$(...)"), and any extra line breaks the parser
    # (live 2026-12-27: an info print made plan fail with "Invalid format")
    print(f"plan: fine-grained count {len(fine)} > matrix cap {MAX_MATRIX_JOBS} "
          f"-> re-packed into {len(chunks)} balanced chunks", file=sys.stderr)
    return _write_plan(chunks)


def _write_plan(chunks: list[dict]) -> list[str]:
    with open("pass1_plan.json", "w") as f:
        json.dump({"chunks": chunks}, f, indent=1)
    return [c["id"] for c in chunks]


def _slug(repo: str) -> str:
    return repo.split("/")[-1].replace("-", "_").replace(".", "_").lower()


def scan_chunk(source_repo: str, shard_paths: list[str], projection: str,
               out_path: str, pop_only: bool = False) -> dict:
    """Column-projection scan of one chunk; writes chunk parquet + shard sidecar."""
    cols = PROJECTION[projection]
    tables, sidecar = [], []
    n_rows = 0
    for p in shard_paths:
        pf = pq.ParquetFile(f"hf://datasets/{source_repo}/{p}")
        avail = [c for c in cols if c in pf.schema_arrow.names]
        md = pf.metadata
        sidecar.append({"shard_path": p, "n_rows": md.num_rows,
                        "row_group_sizes": [md.row_group(i).num_rows
                                            for i in range(md.num_row_groups)],
                        "bytes": int(pf.file_size if hasattr(pf, "file_size") else 0)})
        tbl = pf.read(columns=avail)
        if pop_only and projection == "stack-v3":
            import pyarrow.compute as pc
            stars = tbl.column("github_metadata").field("stars") \
                if "github_metadata" in tbl.column_names else None
            if stars is not None:
                tbl = tbl.filter(pc.greater(pc.fill_null(stars, 0), 5))
        n_rows += tbl.num_rows
        tables.append(tbl)
    out = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pq.write_table(out, out_path)
    sc_path = out_path.replace(".parquet", "_shards.json")
    with open(sc_path, "w") as f:
        json.dump({"source": source_repo, "projection": projection, "shards": sidecar,
                   "rows_read": n_rows}, f, indent=1)
    return {"out": out_path, "rows": int(n_rows), "projection": projection,
            "sidecar": sc_path}


def main() -> None:
    ap = argparse.ArgumentParser(description="PointerMix pass-1 metadata scan")
    ap.add_argument("--plan", default=None, help="manifest path -> emits pass1_plan.json + prints matrix")
    ap.add_argument("--matrix-out", default=None, help="optional JSON file for the matrix list")
    ap.add_argument("--slice-chunk", default=None, help="chunk id from the plan")
    ap.add_argument("--plan-file", default="pass1_plan.json", help="plan file (chunk mode)")
    ap.add_argument("--out", default="pass1/", help="output dir for chunk artifacts")
    a = ap.parse_args()

    if a.plan:
        ids = plan_chunks(a.plan)
        print(json.dumps(ids))
        if a.matrix_out:
            with open(a.matrix_out, "w") as f:
                json.dump(ids, f)
        return

    if not a.slice_chunk:
        ap.error("either --plan or --slice-chunk is required")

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
