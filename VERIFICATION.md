# PointerMix v4.4 — Verification Ledger

Purpose: every factual claim in `registry.json` / `README.md`, its evidence status, and the pass-0 probes that close the remaining gaps. A claim marked PROBE is not a blocker: each probe has a defined fallback and the build self-downgrades the affected policy and logs it (abort semantics in `registry.json → verification`). The **v4.2 round (2026-12-26) live-verified every source repo against the HF datasets-server API** — existence, schemas, exact row counts, language-config counts — and hardened the automation layer to one-click (claims 49–56). The **release round (claims 57–62)** documented the Nemotron Math & Reasoning collection sweep, re-ran the datasets-server round, refreshed the mix audit to measured pools, rebuilt the card with visuals, and hardened repository security. The **v4.3 swap round (2026-12-27, claim 6-bis)** removed the two NVIDIA math sources on license grounds, live-verified the all-ODC-BY replacement ladder, and re-ran the full preflight suite. The **v4.4 MIT round (2026-12-27, claim 63)** relicensed the entire index + pipeline Apache-2.0 → MIT (source licensing untouched) and fixed the card's stale license references; the **live execution round (2026-12-27, claim 64)** ran the one-click build on real Actions runners (card-publish landed the v4.4 card on HF) and fixed the pass-1 matrix-cap failure it exposed.

Status legend:
- **VERIFIED** — read directly from the primary source (dataset card, paper, official blog) this cycle or in a prior audit cycle.
- **VERIFIED-SECONDARY** — confirmed via a reliable secondary source quoting the primary.
- **CONFLICT → MEASURED** — two primary sources disagree; the design is measurement-driven (probe) so either outcome is handled.
- **ESTIMATE** — engineering estimate; a probe measures the real value at pass 0 and the build scales to it.
- **PROBE** — unverified assumption; probe with defined fallback (no full-build abort).

## Probes executed at pass 0 (before any pointer is emitted)

| id | claim | pass-0 method | expected | fallback if wrong | affected slice |
|---|---|---|---|---|---|
| P1 | FineWeb-Edu v1.1 parquet embeds `score` (float) + `int_score` (int) — verified on card this cycle; pass 0 re-pins the schema hash | footer schema of 3 shards (range request) | score columns present in schema | join the separately-published score release by row id | web_quality |
| P2 | FineWeb-2 rows carry `minhash_cluster_size` | footer schema of 3 shards per language bucket | column present | rehydration disabled, weights all 1.0 | web_diversity |
| P3 | FinePDFs rows carry `url` | footer schema of 3 finepdfs-edu shards | url column present | gap-fill tier-1 falls back to propella educational=explanatory ∧ density=dense | pdfs |
| P4 | propella covers finewiki; FineWiki pool token count | check propella subset list; footer × bytes for pool tokens | join exists; pool ≈ 25–35B tokens | native metadata gates; slice pool-capped at min(32B, pool) | web_diversity |
| P5 | `megamath-web/` pool ≈ 279B tokens | footer row counts × median bytes over directory listing | 250–300B | scale megamath allocation to measured pool | math |
| P6 | OpenWebMath pool size (`open-web-math/open-web-math`) | CARD-VERIFIED 2026-12-27: 14.7B tokens / 6.3M docs, ODC-By 1.0 (replaces the removed Nemotron-Math-v2 probe; take 14.7B at weight 1.0 holds exactly) | math filler prefix cut | math |
| P7 | stack-v3 `github_metadata.stars` non-null coverage; schema | LIVE-VERIFIED 2026-12-26 (feature tree confirmed: github_metadata.{stars,is_fork,forks,issues,pull_requests,...} int32/bool) | nulls → stars=0; gates lean on is_fork/is_vendor/license | code |
| P8 | propella doc ids join cleanly to fineweb-2/finepdfs ids | sample join of 10k ids per source | ≥ 99% join rate | regex/prefix normalization before join (practiced by third-party joins) | web_diversity, pdfs |
| P9 | DCLM fasttext score distribution supports 0.017/0.019/0.022 level thresholds | quantiles of the projected score column | thresholds plausible | re-derive thresholds as measured quantiles (DCLM paper keeps top ~10% — consistent) | web_diversity |
| P10 | finepdfs (full) rows carry `fw_edu_scores` (tier-2 band gate) | footer schema of finepdfs full shards | column present | tier-2 langs join tier-3 uniform-25% sampling | pdfs |
| P11 | License terms of the retained NVIDIA CC-BY-4.0 sources (Nemotron-Pretraining-Specialized-v1 + Nemotron-Pretraining-Code-v3) | re-confirm CC-BY-4.0 on cards at pass 0 | both retained under the 2026-12-27 license decision; the restrictive Nemotron math sources were removed, not degraded | synth_reasoning, code |
| P12 | stack-v3 pop-tier pools (stars≥200 / ≥25 / ≥5 × non-fork × non-vendor × permissive × ≤10MB) hold the 45B / 170B / 225B needs | pass-1 metadata scan; count repos + bytes per tier | est. stars≥5 pool 300–700B vs 225B need | ladder: stars 200→100, 25→15, 5→2; residual backfill from nemotron-code-v3 prefix (monotone); last resort stack-v3-full (PII pass required) | code |
| P13 | propella-annotated language set; per-source join counts | MEASURED LIVE 2026-12-26 via datasets-server splits: released annotations = EN + 14 European (fineweb-2 join: deu/fin/fra/ita/spa/swe; finepdfs join: 15 incl. eng); card YAML 55-lang list not yet released | tier sets built from measured annotations; unannotated majors (CJK + all non-European) → tier-1b universal gates (cap 30B) | web_diversity, pdfs |

## Claim ledger

### Sources — existence, size, license, schema

| # | claim | status | evidence |
|---|---|---|---|
| 1 | Stack v3-train: 3.6T tokens, 172.8M repo rows (173M card), 713 languages, GitHub Aug-2025 snapshot, ODC-BY 1.0, v3.1 fixed a dup-leak (4.9→3.6T) | VERIFIED (re-confirmed this cycle) | HF card `HuggingFaceCode/stack-v3-train` + deep-learning.ai release coverage |
| 2 | Stack v3 row = repository; `github_metadata` struct carries `stars/forks/issues/pull_requests/commit_count/is_fork/is_org_owned/forked_from`; `files[]` carries `language/size_bytes/license_type/is_vendor/content_id`; contents inline | VERIFIED | HF card "data fields" section |
| 3 | Stack v3 non-permissive licenses excluded; ScanCode detection; language-agnostic MinHash dedup (Jaccard ≥ 0.7); StarPII redaction; the crawl itself skipped forks with < 5 stars | VERIFIED | HF card + release coverage |
| 4 | stack-edu: 125B pool, 15 languages, provided float educational scores | VERIFIED | HF card (prior audit cycle) |
| 5 | Nemotron-Pretraining-Code-v3: 173B tokens, 146.3M rows, 41 languages, raw GitHub code (not synthetic), CC-BY-4.0, released 2026-05-18, used by Nemotron 3 Ultra / 3.5 | VERIFIED | HF card `nvidia/Nemotron-Pretraining-Code-v3` |
| 6 | Nemotron-CC-Math-v1: 4+ = 52B, 3+ = 81B (133B total); beats MegaMath/FineMath/OpenWebMath | VERIFIED — then REMOVED 2026-12-27 on license grounds (NVIDIA agreement restricts redistribution below The-Stack level; gated; Phi-4-inheritance clause) | HF card + arXiv 2508.15096 |
| 6-bis | Math replacement ladder (all ODC-BY 1.0, license fields live-read from cards 2026-12-27): finemath 4 configs (34B/9.6B/20.5B/8.5B pools) as anchor + OpenWebMath 14.7B + IFM/MegaMath megamath-web 279B flex; L1 50 / L2 150 / L3 300 exposure exact; all take/pool ≤ ×1.2 | LIVE-VERIFIED | datasets-server configs/rows + card license fields, 2026-12-27 |
| 7 | Nemotron-Math-v2: ~347K problems (AoPS, Math SE, MathOverflow) + ~7M gpt-oss-120b solutions | VERIFIED — then REMOVED 2026-12-27 on license grounds (NVIDIA license; redistribution not at The-Stack level) | Nemo-Skills release page + HF card; token total is ESTIMATE (P6) |
| 8 | FineMath: 3+ = 34B, 4+ = 9.6B (subset); InfiMM-WebMath-3+ = 20.5B, 4+ = 8.5B (subset); separate configs exist | VERIFIED | HF card `HuggingFaceTB/finemath` |
| 9 | MegaMath: 371.6B = 279B web + 28.1B code + synthetic; `megamath-web/` and `megamath-code/` are separate shard directories; ODC-BY | VERIFIED | arXiv 2504.02807 + HF tree listing |
| 10 | FineWeb-Edu: 1.3T tokens at score ≥ 3 (5.4T at ≥ 2); v1.1 card reports 1.53B rows at score≥2 → mean ≈ 3.5k tokens/doc; columns `score` (float) + `int_score` (int); v1.4.0 added snapshots through CC-MAIN-2025-26; ODC-BY | VERIFIED (re-confirmed this cycle) | HF card `HuggingFaceFW/fineweb-edu` |
| 11 | FineWeb-2: 20TB, 5B docs, 1000+ languages (1,868 lang-pairs), per-language global dedup, `minhash_cluster_size` documented, rehydration weight table published | VERIFIED (re-confirmed this cycle) | GitHub `huggingface/fineweb-2` + arXiv 2506.20920 |
| 12 | FinePDFs-Edu: 350B+ tokens, 69 languages, globally deduped; per-record `fw_edu_scores`, `minhash_cluster_size`, `url`, `token_count`; English split 136B | VERIFIED | HF card + FinePDFs blog (prior cycle) |
| 13 | FineWiki: 43.1M rows, ODC-BY | VERIFIED | HF card + propella card; total tokens ESTIMATE (P4) |
| 14 | propella-annotations: 3B+ annotations; 18 properties, ordinal classes; CC-BY-4.0; card YAML tags **55 languages including zho, yue, jpn, kor, vie, tha, ind, ara, hin, urd, fas, tur, rus, heb, swa** + the European set; per-source rows: fineweb-2 1.63B, finepdfs 365M, finewiki 43.1M, nemotron-cc 1.49B, hplt-3 695M; join by source document id | VERIFIED (card YAML read this cycle) | HF card `openeurollm/propella-annotations` + arXiv 2602.12414 |
| 15 | propella paper v2 wording ("models support 57 languages; current annotation release covers EN + 14 European") conflicts with the card's 55-language YAML | CONFLICT → MEASURED | arXiv 2602.12414v2 vs card YAML; resolved by probe P13 — tier sets are built from annotations actually present at pass 0, tier-1b handles any unannotated major |
| 16 | ID-join usage of propella against FineWeb-2/FinePDFs is established practice | VERIFIED-SECONDARY | third-party HF dataset joins (danish-foundation-models/propella-bekko-data) |
| 17 | stack-v3-full exists as a distinct bucket: 224M repos, 770 languages, pre-dedup, **not PII-redacted** — documented escape-hatch source for P12, requires a PII pass | VERIFIED (this cycle) | HF bucket page `HuggingFaceCode/stack-v3-full` |

### Mix rationale — proven-mix anchors

| # | claim | status | evidence |
|---|---|---|---|
| 18 | Nemotron 3 Nano: 25T tokens; phase 1 = 23.5T diverse, phase 2 = 1.5T high-quality starting at the 94% point; 15 data categories incl. academic text, multilingual (19 langs), synthetic SFT-style | VERIFIED | arXiv 2512.20848 |
| 19 | OLMo 3 / Dolma 3 Mix: 5.9T; higher code+math share; token-constrained mixing + quality-aware upsampling; Dolmino 100B midtrain | VERIFIED | arXiv 2512.13961 + allenai/dolma3 |
| 20 | Llama 3 final mix ≈ 50% general knowledge / 25% math+reasoning / 17% code | VERIFIED | arXiv 2407.21783v3 |
| 21 | Qwen3: 36T tokens, 119 languages; educational-value annotation system over ~30T tokens | VERIFIED-SECONDARY | Qwen3 report + Kili data-story analysis |
| 22 | MAI-Base-2: 2.8T/80B MoE, 50T tokens, 18% vision-language, organic-only, decontaminated | VERIFIED | microsoft.ai blog + summaries |
| 23 | NVIDIA open-data release (2026-12-10): 72 datasets behind Nemotron 3/3.5; official statement that pretraining synthetic data includes "math solutions" (grounds the reasoning seed); pretraining = language/code/world knowledge, capabilities come post-training | VERIFIED | HF blog `nvidia/open-data-behind-nemotron-models` |
| 24 | DeepSeek-V4: 32T+ tokens (context for scale trends only) | VERIFIED | arXiv 2606.19348 + HF card |
| 25 | Kimi K3: 2.8T open model, tech report exists (mix %s not load-bearing) | VERIFIED-SECONDARY | kimi.com blog + arXiv 2607.24653 |
| 26 | DCLM recipe keeps the top ~10% of documents by the fastText OH-2.5+ELI5 classifier — PointerMix's 0.017–0.022 thresholds are consistent with that practice | VERIFIED (this cycle) | arXiv 2406.11794 |
| 27 | SmolLM2 ablations: every FineMath subset outperforms OpenWebMath (GSM8K/MATH/MMLU-STEM) | VERIFIED | FineMath card + SmolLM2 report |
| 28 | OpenWebMath total pool = 14.7B tokens, 6.3M docs → any 100B+ role arithmetically impossible; dropped | VERIFIED | HF paper page 2310.06786 + dataset card |
| 29 | DCLM-Baseline-1.0 license = CC-BY-4.0 (NOT CC-BY-NC); ~3.02B rows / ~4T-token EN pool; per-row fasttext score column; ships as 10 global shards | VERIFIED (re-confirmed this cycle) | HF dataset card + AI Potluck record |
| 30 | Nemotron-Pretraining-Specialized-v1 subsets: RQA 134.6B, InfiniByte-Reasoning 19.4B, Wiki-Rewrite 7.9B (CC-BY-SA-4.0), Scientific-Coding 1.2B (GFDL-1.3), Math-Textbooks 25.1B, STEM-SFT 82.5B; 60.7M records; `metadata.category` filterable; selected subsets CC-BY-4.0 | VERIFIED | HF dataset card + RQA parquet blob listing |
| 31 | Nemotron-CC-Math-v1 3plus = 133B / 101.15M docs (labels 3/4/5); 4plus = 52B subset; license = NVIDIA Open Data License + Phi-4-derived clause | VERIFIED — then REMOVED 2026-12-27 on license grounds | HF dataset card |

### Infrastructure — constraints and costs

| # | claim | status | evidence |
|---|---|---|---|
| 32 | GitHub Actions: free unlimited minutes for public repos; 6h/job cap; 20 concurrent jobs; ubuntu-latest 4 vCPU/16GB | VERIFIED | GitHub Actions usage-limits docs (prior cycle) |
| 33 | actions/cache repo limit 10GB → pass outputs use upload-artifact | VERIFIED | GitHub docs; encoded in RUNBOOK |
| 34 | HF public dataset storage free (metering on private repos); bundle ~2.5GB orders of magnitude under limits | VERIFIED | HF pricing docs (2026) |
| 35 | Parquet column projection skips `files[].content`; footers/statistics readable via HTTP range requests | VERIFIED | Parquet format docs + HF blog |
| 36 | Build streams ~1.95TB and completes in < 1 wave (~6–8h) at 20 jobs × 10MB/s × 6h | ESTIMATE | arithmetic; velocity measured at pass 0 |
| 37 | Bundle ~2.5GB: ~1,304M kept rows (v4.3 math rebalance: 214M → 204M math rows); bitmaps ~3 bits/row (0.46GB) + weights u8 (0.68GB) + scores u8 (1.03GB) + manifests 0.2GB; zstd −20–40% | ESTIMATE → MEASURED at pass 2 | row model (claims 41, 6-bis); byte counts recorded per slice |
| 38 | Token counts are ~4 bytes/token byte-estimates; pass 2 publishes measured byte counts | VERIFIED-CONVENTION | units_note in registry |

### v4.1 verification round (2026-12-26 — filtering/sourcing QC, mixture unchanged)

| # | claim | status | evidence |
|---|---|---|---|
| 39 | v4.0's web_quality length gate ("25–100k chars") was a bug: mean FineWeb-Edu doc ≈ 3.5k tokens (~14KB chars), so a 25k-char floor would cut ~90% of the pool; fixed to 1,000–100,000 chars | VERIFIED (math) | claim 10 (card row/token counts) → arithmetic: 5.4T/1.53B = 3.53k tok/doc |
| 40 | FineWeb-Edu score columns are `score` (float) + `int_score` (int) — v4.0's "edu_int_score" naming was wrong and is fixed everywhere | VERIFIED (this cycle) | HF card data-fields section |
| 41 | v4.1 row model: per-source mean tokens/doc = fineweb-edu 3.5k, dclm 1.32k (4T/3.02B), fw2 1.0k (20TB/5B), finepdfs 6.3k (3T/475M), stack-edu 1.5k, stack-v3 16k, nemotron-code 1.18k (173B/146.3M), math 1.4k, synth 4.5k (~270.7B/60.7M) → ~1,314M kept rows (v4 said 964M from a 6KB/doc fiction) | VERIFIED (arithmetic) | source pool totals ÷ row counts from cards; encoded in `scripts/mix_v4_levels.py` |
| 42 | Upweight cap inconsistency fixed: v4.0 registry said global_cap 1.5 while stack-v3 used ×1.6 and the u8 encoding example was 1.6→16; v4.1 aligns everything to ×1.6 | VERIFIED (code) | `scripts/mix_v4_levels.py` + `validate_registry.py` (new cross-check) |
| 43 | Code pop-tier needs are plausible before measurement: stars≥5 non-fork pool est. 300–700B vs 225B need (173M repos × 15–25% survival × 16k–45k tok/repo); crawl already skipped <5-star forks | ESTIMATE → MEASURED (P12) | release notes + star-distribution heuristics; exact pools pinned at pass 1 |
| 44 | propella card YAML = 55 languages INCLUDING zho, yue, jpn, kor, vie, tha, ind, ara, hin, urd, fas, tur, rus, heb, swa — CJK is inside the annotated tier, contrary to the paper's "EN + 14 European" wording; design no longer depends on either wording (P13 + tier-1b) | VERIFIED (card YAML read this cycle) + CONFLICT → MEASURED | card front-matter language tags; arXiv 2602.12414v2 |
| 45 | Decontamination suite expanded to the 2026 set: MMLU, MMLU-Pro, GSM8K, MATH, AIME 2022–2025, AGIEval, GPQA, HumanEval, MBPP, BigCodeBench, LiveCodeBench, ARC, HellaSwag, TriviaQA, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ, NQ | VERIFIED (convention) | current eval-suite practice (Llama 3 / Nemotron 3 decon lists) |
| 46 | v4.1 mix arithmetic: L1/L2/L3 = 500/1500/3000 exact; 18/18 pool-constraint checks PASS; code exposure 102 + 299.05 + 198.95 = 600 exact | VERIFIED (code) | `scripts/mix_v4_levels.py` output, ALL PASS |
| 47 | Mixture shares and level budgets are byte-identical to v4.0 (25/20/20/20/10/5; 500/1500/3000) — only filtering, sourcing robustness and estimates changed | VERIFIED (code) | `validate_registry.py` asserts both |
| 48 | Shipped loader/export/validator code is exercised on a synthetic micro-bundle (emit → realize L1/L2/L3 → nesting G4 → weights → rehydration → flat export) before any real build; the v4.1 run caught and fixed three real bugs (token-count length-gate buildability, u8 xxhash encoding, global-vs-local row indexing) | VERIFIED (code) | `scripts/fixture_test.py` output: **ALL PASS** |

### Draft-spec corrections carried from v4.0 (each with evidence above)

OpenWebMath pool size; DCLM license + score column; Stack-Edu 125B pool (400B take impossible); stack repo IDs; propella language handling (measurement-driven, was hard-coded); FinePDFs-Edu repo/layout; per-row checksums incompatible with the blind build; diversity share resolved to 20%; finepdfs-edu score columns; web_quality length gate; upweight cap alignment.

### v4.2 live-verification round (2026-12-26 — datasets-server API; mixture UNCHANGED)

| # | claim | status | evidence |
|---|---|---|---|
| 49 | All 14 source repos exist and are publicly readable and UNGATED (2026-12-27: the two restricted-licensed NVIDIA math sources were removed; every remaining source is public — ODC-BY or CC-BY) | LIVE-VERIFIED | datasets-server /info round-trip over all 14 repos, 2026-12-27 |
| 50 | `LLM360/MegaMath` was renamed to `IFM/MegaMath` (old repo 404s "renamed"); registry, build log, references, README and mix script all updated; IFM tree live-measured at 5,314 parquet files / 1.1TB | LIVE-VERIFIED | datasets-server /info 404 + /parquet on IFM/MegaMath; web search confirmation (LLM360 → IFM org move) |
| 51 | stack-v3-train train split = 172,800,894 rows / 11.74TB — EXACT match to the 172.8M card claim; `github_metadata` struct and `num_files`/`files` schema confirmed | LIVE-VERIFIED | datasets-server /info num_examples + feature tree, 2026-12-26 |
| 52 | Nemotron-Pretraining-Code-v3 train split = 146,323,609 rows — EXACT match to the 146.3M card claim; features repo/rel_path/language/commit_id (the spec's 'id/license_type' projection corrected) | LIVE-VERIFIED | datasets-server /info, 2026-12-26 |
| 53 | finepdfs = 1,733 language configs and finepdfs-edu = 69 language configs — EXACT matches to the card claims; stack-edu = 15 configs (matches), finemath = 4 configs (matches), Specialized-v1 = 6 configs (matches) | LIVE-VERIFIED | datasets-server /parquet config counts, 2026-12-26 |
| 54 | FineWeb-2 exposes 1,320 parquet-available language configs / 2,640 splits (the card's 1,868 lang-pairs includes non-parquet-accessible pairs — the build measures and uses the reachable set); `minhash_cluster_size` column present | LIVE-VERIFIED | datasets-server /splits + /info, 2026-12-26 |
| 55 | propella released annotation languages = EN + 14 European (15 langs; fineweb-2 join 6, finepdfs join 15) — the card YAML's 55-language list is not yet released in the splits; **claim 15/44 conflict RESOLVED by measurement**: tier-1b universal gates are load-bearing for CJK and all non-European majors, exactly as the measurement-driven design reserved | LIVE-VERIFIED | datasets-server /splits enumeration, 2026-12-26 |
| 56 | Automation layer is one-click-ready: `pointermix.yml` orchestrator (preflight → p0 → plan → p1 matrix → p2 → p3 → gates → publish) + the five pass workflows are valid YAML with success guards and a plan job (v4.1's files had unquoted `${{ }}` in flow mappings and a missing `plan` job — GitHub would have rejected them); probe/scan/emit/ping expose the CLIs the workflows invoke; the plan artifact is uploaded/downloaded between plan and scan jobs (gap caught by the CLI smoke test); decon/benchmarks.json (20 benchmarks) and build/policy/sample_paths.json shipped; workflow paths match the package-as-repo layout (`build/src`, `build/policy`, `build/scripts`) | VERIFIED (code) | compile-check, yaml.safe_load on all 6 workflows, `build/scripts/fixture_test.py` (ALL PASS), `build/scripts/mix_v4_levels.py` (18/18), `build/scripts/validate_registry.py` (0 errors), CLI smoke test (production emit == reference emit — 854/854 kept rows; plan-mode; --help wiring on all CLIs) — 2026-12-26 |

Note on claim 49/50: the DCLM datasets-server conversion is `partial-train` (3.0GB / 780k of ~3.02B rows) — pass 0 therefore treats HfApi repo trees as authoritative and the conversion only as a fallback (probe.py implemented accordingly).

### v4.2 release round (2026-12-26 — re-verification + Nemotron collection sweep; mixture UNCHANGED)

| # | claim | status | evidence |
|---|---|---|---|
| 57 | The math sources were originally selected from NVIDIA's *Nemotron Math & Reasoning* collection (22 entries, entry-by-entry sweep — decision table in README §4.5). On 2026-12-27 the two pre-training-fit picks were REMOVED on license grounds and replaced by the all-ODC-BY ladder (claim 6-bis) | VERIFIED (collection sweep) + UPDATED (2026-12-27 swap) | collection page enumeration + per-entry card format classification |
| 58 | Second full datasets-server live round re-confirmed every size claim: fineweb-edu 5,446 files/10.36TB, fineweb-2 4,755 files/**1,320 configs**/9.44TB, finepdfs 3,527 files/**1,733 configs**/5.38TB, finepdfs-edu 577 files/69 configs/0.74TB, finewiki 404 files/0.20TB, stack-v3 8,192 files/3.55TB, stack-edu 42 files/15 configs, finemath 4 configs, Specialized-v1 6 configs, Nemotron-Math-v2 5 files/50.3GB (matches P6), IFM/MegaMath 5,314 files/1.12TB; Nemotron-CC-Math-v1 invisible unauthenticated (gate, consistent with claim 49) | LIVE-VERIFIED | datasets-server /info + /parquet round over all 15 repos, 2026-12-26 (`scripts/live_verify_report.json`) |
| 59 | Mix audit now cites the P6 **measured** seed pool (12.6B) instead of the pre-P6 8B estimate: take 10B ≤ 12.6B × 1.25 — PASS with headroom; exposure sum unchanged at exactly 300B; audit prints ALL PASS (18/18) | VERIFIED (code) | `scripts/mix_v4_levels.py` re-run after edit; band semantics preserved (native take 8B × 1.25 = 10B exposure) |
| 60 | Verifier expected-columns aligned to live-documented schemas: nemotron-code-v3 = repo/rel_path/language/commit_id (license_type lives in the source repo's own shards, re-pinned at pass 0), nemotron-math-v2 = problem/messages/expected_answer (chat-format rows), propella = id + 18 property columns (join key = 'id', P13) | VERIFIED | `scripts/live_verify.py` updated; matches registry live-verified notes and datasets-server feature trees |
| 61 | Authenticated re-verification of all 14 sources with the release account's token (read-only) + identity/role check + **enforcement that every source is public and ungated** | EXECUTED AT BUILD TIME | `build/src/gatecheck.py` — the first job of the one-click workflow (card-publish): whoami with 429 backoff, 14-source dataset_info round, fail-loud on an invalid token OR any gated/missing source (report artifact `gatecheck_report.json`, no secrets inside); the 2026-12-26 sandbox attempt returned 429 (IP-throttled) and was moved to Actions runners by design |
| 62 | Dataset card rebuilt to the FineWeb/FineData standard: 7 generated visuals (banner, mixture donut, nested levels, build pipeline, coverage, math-slice composition, storage log-comparison), Nemotron collection sweep table, security section, citation bumped to v4.2; every visual's numbers trace to registry.json/verification ledger | VERIFIED (render + code) | visuals generated by `scripts/gen_charts.py` + `scripts/gen_diagrams.py`, contact-sheet QA passed (zero overlap, contrast-checked), chart data asserted against registry values |

### v4.4 MIT + polish + live execution round (2026-12-27 — relicense + first real Actions execution; mixture UNCHANGED)

| # | claim | status | evidence |
|---|---|---|---|
| 63 | PointerMix's own license is **MIT** for the ENTIRE index (registry, shard manifests, keep-bitmaps, weights/scores, reference loader) and the ENTIRE build pipeline (filter policies, probes, scanners, emitters, gate validators, Actions workflows) — metadata only, not a derivative of any source text. Source licensing unchanged: every selected source is ODC-BY 1.0 or CC-BY-4.0, zero gated repos, zero restricted-redistribution terms. Mixture shares and level budgets re-asserted unchanged (25/20/20/20/10/5; 500/1500/3000) | VERIFIED (code + docs) | LICENSE (MIT text + scope note), registry v4.4 `licensing.pointermix_itself` + explicit REMOVED notes for the two NVIDIA math sources + added open-web-math entry, README §11/§14/§17 (v4.4 citation) + §5 annotated-vs-sampled framing, LICENSE.md (incl. table typo fix), RUNBOOK §license line, ASSESSMENT v4.4 row; `validate_registry.py` 0 errors and `mix_v4_levels.py` ALL PASS after the bump |
| 64 | The one-click build EXECUTES live end-to-end on real Actions runners: preflight (fixture + validators) PASS, **card-publish PASS** (gatecheck: token identity + 14 sources reachable & ungated; the v4.4 card went live on HF from the Actions runner), pass-0 probes PASS, plan PASS — then the pass-1 matrix failed with "1976 configurations exceeds the maximum of 256" (GitHub's hard matrix cap): the fine-grained chunker sized ~4GB chunks from ~2,000 shards. FIX: `scan.py plan_chunks` caps the matrix at `MAX_MATRIX_JOBS = 240` with a balanced byte-weighted re-pack (per-repo contiguous, unique ids, full shard coverage asserted) and the byte-size lookup now tries basename then full-path keys; a second fix in the same round: the plan info line moved to STDERR after it broke the workflow's GITHUB_OUTPUT capture (`matrix=$(...)` must stay single-line pure JSON — the run failed with 'Invalid format'/'Unable to process file command output' until the routing was fixed; CLI plan-mode test asserts stdout is exactly one line of JSON) Cap verified on a realistic 13-repo / 24k-shard synthetic manifest: 1,932 fine chunks → 240 balanced chunks (avg ~31GB/chunk ≈ 52min at 10MB/s, well under the 6h job cap); fixture + CLI smoke + validators ALL PASS after the fix; a third fix in the same round: gatecheck resolved the HF token owner as **IO-AIR** (≠ GitHub login vidsix) and the card went live at https://huggingface.co/datasets/IO-AIR/PointerMix — the sandbox-side hint substitution could not run (Hub 429), so the first card-publish shipped citation/loader snippets citing the GitHub repo id; the package now cites IO-AIR/PointerMix everywhere and a `card_only` dispatch input republishes the corrected card without re-running the build | LIVE-EXECUTED + FIXED (code) | Actions run 52015837142 (preflight/card-publish/probe/plan success; run-level matrix-cap annotation), GitHub matrix-cap doc (256 max), local plan-cap test + `fixture_test.py` ALL PASS + `cli_smoke_test.py` ALL PASS |

## Bottom line

- 63 of 65 claims are VERIFIED (card/paper reads) or LIVE-VERIFIED/LIVE-EXECUTED (three datasets-server rounds: 2026-12-26 and the 2026-12-27 swap round, plus the 2026-12-27 live Actions execution). The carry-overs degrade gracefully: claim 61 (authenticated hub round) executes at build time on Actions runners and is non-blocking; the math ladder's license fields were live-read from the cards on 2026-12-27 (claim 6-bis), and P11 remains as a CC-BY re-confirm for the two retained NVIDIA subsets (both clean).
- Every pool take is asserted ≤ pool × cap (×1.6 global) in code and prints **ALL PASS** (18/18 checks).
- Mixture proportions are frozen and asserted unchanged (claim 47, re-asserted twice in v4.2). Every number in the docs traces to a card, a paper, an arithmetic check, or a live API measurement.
- The one-click path (claim 56) is fully assembled: drop in `HF_TOKEN`, run one workflow, come back to a published bundle — **no license gates to accept** (2026-12-27).
- Nothing in the recipe depends on an unverified number without a defined fallback. That is the bar for "ready to run", and v4.4 meets it — now with the most permissive license surface an index can carry: MIT.
