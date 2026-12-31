# PointerMix v4.3 — Build Runbook

Everything needed to go from this skeleton to a published HF dataset. Four passes, all on free GitHub Actions, deterministic and resumable per shard. Companion docs: `registry.json` (source of truth), `README.md` (dataset card), `VERIFICATION.md` (claim ledger + probes P1–P13). Reference implementations ship in this package: `loader.py` (level views + rehydration), `build/src/` (pipeline modules), `build/workflows/` (Actions: one-click orchestrator + pass skeletons), `build/policy/` (filter predicates), `build/scripts/` (fixture test + mix audit + registry validator), `decon/` (benchmark suite config).

## 0-bis. The one-click path (recommended)

Everything below is automated in `build/workflows/pointermix.yml` — a single Actions workflow that chains preflight → pass 0 → plan → pass 1 (matrix) → pass 2 → pass 3 → gates G1–G9 → publish (approval-gated). To run it:

**Fully automated option:** with the release package in hand, run the launcher — it creates the GitHub repo, activates the workflows into `.github/workflows/`, writes the `HF_TOKEN` Actions secret (encrypted sealed box), pushes, and dispatches the build workflow:

```
export GITHUB_TOKEN=github_pat_...     # fine-grained: repo create + push + secrets
export HF_TOKEN=hf_...                 # sealed into Actions secrets, never stored on disk
python3 scripts/gh_launch.py           # env vars only; nothing secret touches the repo tree
```

Manual option (what the launcher automates):

1. Create a public GitHub repo with the package contents (registry.json, loader.py, build/, scripts, decon/, docs, assets/) and copy `build/workflows/*.yml` to `.github/workflows/`.
2. Add repo secret `HF_TOKEN` (write scope on the target dataset repo).
3. **Nothing.** Since the 2026-12-27 license decision there are no gated sources and no manual acceptance steps — every source is public and ODC-BY/CC-BY. The build's first job (`card-publish` → `gatecheck.py`) verifies token identity and that ALL sources are reachable and ungated in minute 3 and fails loud if the registry drifted — it never burns hours of compute on a doomed run.
4. Actions → `pointermix (one-click build)` → Run workflow → fill in the target dataset repo basename (the namespace is auto-resolved from `HF_TOKEN`, so `IO-AIR/PointerMix` lands under whoever owns the token (gatecheck resolves the namespace from HF_TOKEN; live 2026-12-27: token owner = IO-AIR, GitHub login = vidsix)) and tag (`v4.4`).
5. The dataset card goes live on HF within ~3 minutes (card-publish job: skeleton + registry + docs + assets + `BUILD_STATUS.md`); come back in ~2–4 h: gates must show ALL PASS, approve the `publish-gate` environment, and the pointer bundle is pushed to the same repo and `BUILD_STATUS.md` flips to COMPLETE.

## 0. Build repo layout

The build repo **is this package, pushed verbatim** — no file shuffling:

```
pointermix-build/            (= the whole pointermix/ package)
  registry.json              # source of truth (machine-readable spec)
  loader.py                  # reference loader (realize L1/L2/L3 + rehydrate)
  build_log.json              # estimated values; pass 2 replaces with measured
  README.md / VERIFICATION.md / RUNBOOK.md / ASSESSMENT.md / LICENSE
  build/
    src/                      # footer/probe/scan/emit/ping/validate/export_flat/publish + requirements.txt
    policy/                   # filter predicates as code + live-verified sample_paths.json
    scripts/                  # fixture_test.py, mix_v4_levels.py, validate_registry.py
    workflows/                # pointermix.yml (one-click) + p0..p4 (targeted re-runs)
  decon/benchmarks.json      # 20-benchmark 2026 decon suite config
```

Workflow step paths (`build/src/...`, `build/policy/sample_paths.json`, `build/scripts/...`) assume exactly this layout — push the package to a GitHub repo and they resolve.

## 1. Prerequisites

- Public GitHub repo (unlimited Actions minutes). Secrets: `HF_TOKEN` (write scope on the target dataset repo). `GITHUB_TOKEN` is implicit.
- **No gated sources:** all 14 sources are public and ungated (2026-12-27 license decision); `gatecheck.py` fails the build if any source reports `gated=True`.
- Target HF repo: `<your-org>/pointermix` (dataset). Public storage on HF is free (metering applies to private repos); the ~2.5 GB bundle is orders of magnitude under any limit. Create empty, private until you flip public.
- Runner: `ubuntu-latest` (4 vCPU / 16GB RAM / 14GB disk is sufficient — pass outputs are small).

## 2. Environment (pin exact)

```
python 3.11, pyarrow>=17, numpy, fsspec, pyroaring, xxhash,
zstandard, huggingface_hub>=0.26, requests
```

(see `build/src/requirements.txt`; no blake3 — per-row hashing dropped; integrity = HF per-file SHA256 + pass-3 pings.)

## 3. Pre-flight: fixture test (run before the real build, ~2 min)

`python build/scripts/fixture_test.py` (also runnable as `python scripts/fixture_test.py` from the dev workspace) emits a synthetic micro-bundle (three fake sources), runs the shipped emit logic, then loads it with `loader.py` and asserts: per-level row sums, bitwise nesting (G4), weight clamping at L1/L2 vs baked weights at L3, score-ranked prefix cuts, pointer→text rehydration, and flat-export round trip. Must print **ALL PASS** — the v4.1 run caught three real bugs this way. Re-run it whenever `loader.py`, `emit.py`, or any policy module changes.

## 4. Phase A — pass 0 probes (one job, ~20 min)

Run `probe.py --sample-paths policy/sample_paths.json --manifest pass0_manifest.json --out build_log_probe.json`: it discovers each source's shard tree LIVE (HfApi repo listing first — authoritative; datasets-server `/parquet` fallback — note its conversion is partial for large repos, live-verified for DCLM), reads footers over HTTP range requests, runs probes P1–P13, and writes the shard manifest that feeds the pass-1 chunk plan. P13 enumerates propella annotation languages + join counts; P12 measures stack-v3 pop-tier pools during pass 1. Outcomes:

- Expected → record in `build_log.json`.
- Fallback → policy auto-downgrades (e.g., P10 finepdfs scores missing → tier-2 langs join tier-3 deterministic sampling; P9 dclm quantiles off → re-derive thresholds as measured quantiles; P12 pop-tier short → stars ladder 200→100/25→15/5→2 + nemotron prefix backfill; P13 language gaps → lang_table default threshold 0.3). **Never abort the run**; downgrade is recorded per slice.
- Hard abort ONLY on schema-hash mismatch vs `registry.json` revision pin (means the source moved — re-pin).

## 5. Phase B — pass 1 metadata scan (job matrix, ~1–3h total at slim bandwidth)

Chunking table (chunks sized to finish ≪ 6h; matrix cap 256 respected):

| slice | projected columns (content NEVER read; v2.1-slim = policy-consumed only) | chunks | est. streamed |
|---|---|---|---|
| web_quality | int_score, token_count, language_score | ~30 | ~0.01TB |
| web_diversity / dclm | fasttext score (10 global shards) | ~10 | ~0.01TB |
| web_diversity / fineweb-2 | language, language_score, minhash_cluster_size | ~60 | ~0.04TB |
| web_diversity / finewiki | language | ~5 | ~0.01TB |
| code / stack-v3 | `github_metadata`, `num_files` | ~60 | ~0.08TB |
| code / stack-edu | float score | ~5 | ~0.01TB |
| code / nemotron-code-v3 | repo, language | ~10 | ~0.01TB |
| pdfs | fw_edu_scores, language, token_count (finepdfs-edu + finepdfs full) | ~20 | ~0.04TB |
| math (all five sources) | int_score/score/config band routing | ~15 | ~0.03TB |
| synth_reasoning | metadata.category (Specialized-v1) | ~5 | ~0.01TB |

Total ≈ **0.25 TB** (v2.1-slim; ~80% below the v4.3 fat projection) — measured live: a 77-shard FineWeb-Edu chunk fetched 1,193 MB vs 9,092 MB on the fat path (87% cut), chunks complete in ~30 min even through an HF throttle wave.

Notes:
- Per-language quality gates ship in `build/lang_table.json` (1,929 real tuned LID thresholds extracted from the FineWeb-2 repo configs); emit joins them per row against the `language_score` column. The propella per-document join is deferred to v4.5 (5.9B-row corpus; cross-source URL dedup rides with it).
- Stack-v3 pop gating runs ONLY in emit (stars ladder). `POP_ONLY` must stay false: a scan-time stars filter drops rows before the chunk parquet is written, the survivors' source row ordinals are lost, and no pointer built from such a chunk can be correct (run #16: sidecar kept unfiltered counts, emit (code) died on `parquet rows 164002 != sidecar 8774539`). scan.py now records post-filter counts + a `pop_filtered` flag and emit.py refuses flagged chunks.
- P12 outputs: repo count + token bytes per pop tier (stars≥200 / ≥25 / ≥5), pinned in `build_log.json`; the emit step applies the fallback ladder only if a tier is short.
- Artifacts: `pass1/<slice>/<chunk>.parquet` via `actions/upload-artifact` (NOT `actions/cache` — its 10GB repo limit is a real constraint; artifacts have no such cap for public repos; set retention 90 days).

## 6. Phase C — pass 2 emit + pass 3 ping

- `emit.py` per slice: consume ONLY this slice's sources' pass-1 chunks (registry maps each source to one slice), streaming each chunk parquet in batches split at shard boundaries -> per-shard LOCAL-index roaring keep-bitmaps (keep.roaring, PMXK container), per-shard zstd u8 blobs for weights (factor x10, only where baked weights exist) and scores (only where native scores exist), shard manifests (path, n_rows, row-group map, xxhash64, byte size). Policies run vectorized where implemented (web_quality, web_diversity, pdfs, code/stack-edu) and bit-identical to the per-row reference (test_policy_vector.py); constant-outcome sources (nemotron-code, megamath, owm, finewiki) consume only the sidecar. In CI (--stream) the job lists this run's pass1-* artifacts and pulls its own one at a time (download -> consume -> delete): run #15's emit downloaded all 218 chunks (76 GB) per job and died on 'No space left on device'. NO per-row hashes; NO weights_anneal overlay.
- `ping.py`: HTTP HEAD + footer row-count match on every pointed shard. 100% pass required by gate G8.
- Level views need no build work: the loader ranks kept rows on (score desc, row_idx asc) and prefix-cuts; exact thresholds and measured row counts from pass 1 are pinned in `build_log.json`.

## 7. Validation gates G1–G9 (all must PASS before publish)

| gate | check |
|---|---|
| G1 | per-level per-slice token sums == registry targets (L1 500 / L2 1500 / L3 3000) |
| G2 | pool-constraint audit ALL PASS (re-run `scripts/mix_v4_levels.py` semantics against measured pools) |
| G3 | every bitmap row index < source n_rows from pass-0 footers |
| G4 | nesting: L1 bitmap ⊆ L2 bitmap ⊆ L3 bitmap per slice (bitwise AND) |
| G5 | decontamination: zero overlap with benchmark URL/ID hash set (MMLU, MMLU-Pro, GSM8K, MATH, AIME 2022–2025, AGIEval, GPQA, HumanEval, MBPP, BigCodeBench, LiveCodeBench, ARC, HellaSwag, TriviaQA, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ, NQ) |
| G6 | 0.1% random audit sample opened and read; junk rate below policy threshold per slice |
| G7 | bundle ≤ 3GB compressed (expect 2.0–2.6GB; v4.3 row model ~1,304M kept rows) |
| G8 | pass-3 pings: 100% of pointed shards exist and row-counts align |
| G9 | within-level uniqueness: no (slice, row) repeated inside one level except via baked weight > 1 |

## 8. Phase D — push to Hugging Face

```
python src/publish.py --repo <your-org>/pointermix --tag v4.4
```

- Uploads `registry.json`, `slices/*/` (bitmaps, weights, scores, manifests), `decon/`, `policy/`, `loader.py`, `build_log.json` via `huggingface_hub` (xet-backed).
- Generates the dataset card from `registry.json` + `README.md`: per-slice coverage/source/license table, probe outcomes and downgrades, pinned level thresholds, measured byte counts, loader snippet.
- License section lists each source's license verbatim (ODC-BY 1.0 ×10, CC-BY-4.0 ×4 — zero restricted-redistribution licenses since the 2026-12-27 math swap) with the pointer-based-use statement; PointerMix itself is **MIT** for the entire index and the entire pipeline.
- Tag `v4.3`; flip the repo public when gates are archived in the card.

## 8-bis. Card maintenance — blob-backed images + serving self-verification

Card images (7 PNGs, 70–350 KB) are stored as **plain git blobs, not LFS**: the
`*.png` filter rule is stripped from the repo's `.gitattributes` and the images
are re-uploaded after the pointers are deleted. Plain blobs serve inline from
git storage with no LFS/CDN redirect, so a card can never go live with broken
image icons again (the 2026-12-27 incident: a rate-limit storm split the
publish — README uploaded, images not — and users saw error triangles).

`build/src/publish.py` (card mode) ends with a **serving self-verification**:
every image plus `README.md` and `registry.json` are fetched back through their
public `/resolve/` URLs and must return HTTP 200 with exact expected bytes —
`ASSET OK <path> (<n> bytes, PNG verified)` lines in the log, `CARD VERIFY: 9/9 OK`
at the end. Fail loud before anyone sees a broken card.

Maintenance workflow `build/workflows/card_fix.yml` (active copy:
`.github/workflows/card_fix.yml`):

- **auto**: fires once the `pointermix (one-click build)` run completes
  (`workflow_run`), with no queue contention against the scan fleet and no
  commit race with the bundle publish;
- **manual**: `gh workflow run "pointermix (card fix + verify)" -R vidsix/pointermix`
  (HF repo id re-resolved from `HF_TOKEN`'s namespace when omitted).
- All Hub calls are retry-wrapped (8 attempts, exponential backoff) so a HF
  rate-limit storm degrades to slow instead of to a half-published card.


## 9. Determinism & resume

- Every chunk keyed by (source revision hash, slice, chunk-id, policy hash). Rerun skips existing artifacts.
- Sampling is seeded via xxhash of (row-id, policy-hash) — no RNG state, re-runs reproduce bit-exactly.
- All passes idempotent; a killed 6h job resumes at its chunk, not the slice.

## 10. Failure modes

| failure | mitigation |
|---|---|
| HF 429 rate limits | token-authenticated requests + exponential backoff; chunk retries |
| source shard moved/schema drift | pass-0 hash pin aborts that slice's chunk; re-pin registry revision |
| source repo renamed (seen live: LLM360→IFM) | pass-0 existence check catches it; update registry + re-run |
| a source reports gated=True (registry drift alarm) | `gatecheck.py` fails loud in minute 3 — remove/replace the source in the registry; no manual acceptance is ever performed |
| datasets-server conversion partial (seen live: DCLM partial-train) | probe.py uses HfApi repo tree as authoritative; conversion only as fallback |
| stars field sparse | P7 fallback: stars=0, gates shift to is_fork/is_vendor/license |
| pop-tier pool short (P12) | stars ladder 200→100 / 25→15 / 5→2; nemotron-code prefix backfill; last resort stack-v3-full (PII pass required) |
| dclm score quantiles off spec | P9 fallback: thresholds = measured quantiles; or swap the EN diversity floor to the FineWeb-Edu 3–4 band (same pool, ODC-BY) |
| finepdfs full lacks fw_edu_scores | P10 fallback: tier-2 languages join tier-3 uniform-25% sampling |
| propella language gaps (P13) | per-language lang_table thresholds carry every language (default 0.3); tier sets always measured |
| propella join deferred (v4.4) | native per-language LID gates; per-document 18-property join lands in v4.5 |
| 6h job cap hit | chunk smaller (all chunks sized at ≤ 4h by default) |
| artifact expiry (90d) | publish bundle immediately after G1–G9; bundle is the durable artifact |
| lang_table misses a language (rare) | default threshold 0.3; tiers measured at build time |
| a CC-BY source's license terms change (P11 re-confirm) | swap the affected subset per its documented fallback ladder (all selected subsets have defined, license-clean fallbacks) |

## 11. Cost & time summary

| item | value |
|---|---|
| pass 0 | 1 job × ~20 min |
| pass 1 | ~220 chunk-jobs × ≤ 4h, ~1.95TB streamed (a re-run with `prev_run` reuses integrity-checked chunks from that run and re-scans only the rest) |
| pass 2 | 6 jobs × minutes |
| pass 3 | ~30 jobs × minutes (~50–80k HEAD requests) |
| wall clock | **~2–4 hours end to end** (slim pass-1; measured live 2026-12-28) |
| cost | **$0** (public repo) |
| hosted footprint | **~2.5GB** on HF public (free) |
| trainer-side rehydration | ~12TB raw / ~3.6TB zstd read from pointed row-groups only (L3) |
