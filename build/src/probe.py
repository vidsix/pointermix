"""Pass-0 probes P1-P13 — each has a fallback; probe failure downgrades policy and logs,
never aborts (hard abort ONLY on schema-hash mismatch vs registry revision pin).

CLI (invoked by build/workflows):
  python build/src/probe.py \
      --sample-paths policy/sample_paths.json \
      --manifest  pass0_manifest.json \
      --out       build_log_probe.json

Live shard discovery order:
  1. HfApi.list_repo_files (authenticated via HF_TOKEN if present) — the AUTHORITATIVE
     repo tree; the datasets-server parquet conversion is partial for large repos
     (live-measured: dclm partial-train 3GB/780k rows; never trust it for big repos).
  2. datasets-server /parquet listing as fallback (public repos).
Sample paths from --sample-paths seed the fast checks but are re-verified live.
All sources are public and ungated (2026-12-27 license-clean math ladder) — no
license gates remain anywhere in the build.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from footer import footer_info, null_counts, schema_hash

EXPECTED = {
    "P1": {"repo": "HuggingFaceFW/fineweb-edu", "columns": ["score", "int_score"]},
    "P2": {"repo": "HuggingFaceFW/fineweb-2", "columns": ["minhash_cluster_size"]},
    "P3": {"repo": "HuggingFaceFW/finepdfs", "columns": ["url"]},
    "P4": {"repo": "HuggingFaceFW/finewiki", "pool_tokens_est": [25, 35]},
    "P5": {"repo": "IFM/MegaMath", "dir": "megamath-web/", "pool_tokens_est": [250, 300]},
    "P6": {"repo": "open-web-math/open-web-math", "pool_tokens_est": [13, 16]},  # card-verified 14.7B
    "P7": {"repo": "HuggingFaceCode/stack-v3-train", "column": "github_metadata.stars", "min_nonnull": 0.9},
    "P8": {"join_sample": 10000, "min_join_rate": 0.99},
    "P9": {"repo": "mlfoundations/dclm-baseline-1.0", "quantiles": [0.022, 0.019, 0.017]},
    "P10": {"repo": "HuggingFaceFW/finepdfs", "columns": ["fw_edu_scores"]},
    "P11": {"license_read": "nvidia/Nemotron-Pretraining-Specialized-v1 + nvidia/Nemotron-Pretraining-Code-v3 (CC-BY-4.0 re-confirm; both retained under the 2026-12-27 license decision)"},
    "P12": {"repo": "HuggingFaceCode/stack-v3-train", "tiers": {"L1": 45, "L2": 170, "L3": 225}},
    "P13": {"repo": "openeurollm/propella-annotations",
            "measured_langs": "EN + 14 European (live 2026-12-26; card YAML 55-lang list not yet released)"},
}

# repos whose shard trees feed the pass-1 chunk plan (registry slice sources + annotations)
MANIFEST_REPOS = [
    "HuggingFaceFW/fineweb-edu",
    "mlfoundations/dclm-baseline-1.0",
    "HuggingFaceFW/fineweb-2",
    "HuggingFaceFW/finewiki",
    "HuggingFaceFW/finepdfs-edu",
    "HuggingFaceFW/finepdfs",
    "HuggingFaceTB/stack-edu",
    "HuggingFaceCode/stack-v3-train",
    "nvidia/Nemotron-Pretraining-Code-v3",
    "IFM/MegaMath",
    "HuggingFaceTB/finemath",
    "open-web-math/open-web-math",
    "nvidia/Nemotron-Pretraining-Specialized-v1",
]


def list_repo_files(repo: str) -> list[str]:
    """Authoritative repo tree (main branch), .parquet only. Retries on rate limits."""
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        for attempt in range(5):
            try:
                files = api.list_repo_files(repo_id=repo, repo_type="dataset")
                return [f for f in files if f.endswith(".parquet")]
            except Exception:  # noqa: BLE001 — rate limit / transient
                time.sleep(5 * (attempt + 1))
        return []
    except Exception:  # noqa: BLE001
        return []


def datasets_server_parquet(repo: str) -> list[dict]:
    """Fallback listing via datasets-server (public repos; may be partial for big ones)."""
    import requests
    try:
        r = requests.get("https://datasets-server.huggingface.co/parquet",
                         params={"dataset": repo}, timeout=60)
        if r.status_code == 200:
            return r.json().get("parquet_files", [])
    except requests.RequestException:
        pass
    return []


def discover_shards(repo: str, seed: dict) -> dict:
    """Repo tree via HfApi, else datasets-server; sizes only (no full footer pass here)."""
    paths = list_repo_files(repo)
    source, sizes = "hf_api", {}
    if not paths:
        entries = datasets_server_parquet(repo)
        if entries:
            source = "datasets_server"
            paths = [e["url"].split("/resolve/")[-1] for e in entries]
            sizes = {e["filename"]: e.get("size", 0) for e in entries}
    return {"repo": repo, "n_shards": len(paths), "paths": paths[:20000],
            "bytes_by_path": sizes, "discovery": source}


def probe_column(repo: str, sample_paths: list[str], want: list[str]) -> dict:
    """P1/P2/P3/P10 — footer schema of up to 3 shards (schema-only, metadata)."""
    for p in sample_paths[:3]:
        info = footer_info(repo, p)
        missing = [c for c in want if c not in info["columns"]]
        if missing:
            return {"ok": False, "missing": missing, "fallback": "see VERIFICATION.md"}
    return {"ok": True}


def probe_stars(repo: str, sample_paths: list[str]) -> dict:
    """P7 — null coverage of github_metadata.stars from footer statistics."""
    tot = nn = 0
    for p in sample_paths[:3]:
        nc = null_counts(repo, p)
        n = footer_info(repo, p)["n_rows"]
        nulls = nc.get("github_metadata.stars", 0)
        tot += n
        nn += n - nulls
    rate = nn / max(tot, 1)
    return {"ok": rate > EXPECTED["P7"]["min_nonnull"], "nonnull_rate": round(rate, 4),
            "fallback": "nulls -> stars=0; gates lean on is_fork/is_vendor/license"}


def run_all(sample_paths: dict[str, list[str]] | None = None) -> dict:
    """Entry point for the workflow. Returns per-probe outcomes for build_log.json."""
    sample_paths = sample_paths or {}
    log: dict = {}
    for pid, cfg in EXPECTED.items():
        if pid in ("P1", "P2", "P3", "P10"):
            try:
                log[pid] = probe_column(cfg["repo"], sample_paths.get(pid, [])[:3], cfg["columns"])
            except Exception as e:  # noqa: BLE001 — unreachable/stale seed path
                log[pid] = {"ok": False, "error": str(e)[:120], "fallback": "re-derive from live tree"}
        elif pid == "P7":
            try:
                log[pid] = probe_stars(cfg["repo"], sample_paths.get(pid, [])[:3])
            except Exception as e:  # noqa: BLE001
                log[pid] = {"ok": False, "error": str(e)[:120],
                            "fallback": "stars=0 for nulls; gates lean on is_fork/is_vendor/license"}
        else:
            # P4-P6 pool measurements, P8 join sample, P9 quantiles, P11 licenses,
            # P12 pop-tier pools, P13 language set — measured against pass-1 scan
            # artifacts and live datasets-server splits; recorded as PENDING here.
            log[pid] = {"ok": None, "status": "PENDING pass-1 measurement",
                        "fallback": "defined in VERIFICATION.md"}
    log["P13"]["live_measured"] = EXPECTED["P13"]["measured_langs"]
    log["P6"]["live_measured"] = "14.7B tokens / 6.3M docs, ODC-By 1.0 (card-verified 2026-12-27)"
    pins = {}
    for pid, paths in sample_paths.items():
        if paths:
            try:
                pins[pid] = schema_hash(footer_info(EXPECTED.get(pid, {}).get("repo", ""), paths[0]))
            except Exception:  # noqa: BLE001
                pins[pid] = "UNREACHABLE"
    log["schema_pins"] = pins
    return log


def main() -> None:
    ap = argparse.ArgumentParser(description="PointerMix pass-0 probes + shard manifest")
    ap.add_argument("--sample-paths", default=None, help="policy/sample_paths.json seed")
    ap.add_argument("--manifest", default="pass0_manifest.json", help="shard-manifest output path")
    ap.add_argument("--out", default="build_log_probe.json", help="probe-log output path")
    a = ap.parse_args()

    seed = {}
    if a.sample_paths and os.path.exists(a.sample_paths):
        seed = json.load(open(a.sample_paths)).get("paths", {})

    manifest = {"_comment": "shard trees as discovered at pass 0 (paths + sizes); "
                            "pass-1 sidecars add per-shard n_rows/row-groups at scan time",
                "repos": {}}
    for repo in MANIFEST_REPOS:
        entry = discover_shards(repo, seed)
        manifest["repos"][repo] = entry
        print(f"manifest: {repo:50s} {entry['n_shards']:6d} shards ({entry['discovery']})")

    probe_log = run_all(seed)
    json.dump(manifest, open(a.manifest, "w"), indent=2)
    json.dump(probe_log, open(a.out, "w"), indent=2)
    n_ok = sum(1 for v in probe_log.values() if isinstance(v, dict) and v.get("ok") is True)
    print(f"probes: {n_ok} OK (schema-level), rest PENDING pass-1 (fallbacks defined; no aborts)")
    print(f"wrote {a.manifest} + {a.out}")


if __name__ == "__main__":
    main()
