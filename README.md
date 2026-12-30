---
license: mit
task_categories:
- text-generation
language:
- en
- multilingual
- zh
- yue
- ja
- ko
- de
- fr
- es
- it
- pt
- ru
- ar
- hi
- ur
- fa
- vi
- th
- id
- tr
- pl
- nl
- uk
- sv
- he
- sw
- el
- bn
- hu
- ro
- cs
- bg
- da
- fi
- no
size_categories:
- 1B<n<10B
pretty_name: PointerMix v4.4
tags:
- pretraining
- dataset-mixture
- pointer-index
- multilingual
- code
- math
- synthetic-reasoning
- levels
- fineweb-edu
- stack-v3
- dclm
- nemotron
---

![PointerMix](assets/banner.png)

# PointerMix — a 3T-token pretraining mixture shipped as a pointer index

**PointerMix is not a text dataset. It is a machine-readable index** — filters, quality gates, sampling weights and level views over the best open corpora of 2025–2026 — that lets you *rehydrate* a complete, license-clean, deduplicated 500B / 1.5T / 3T-token pretraining mixture at any scale, without shipping 20 TB of text. (A 20-benchmark decontamination ledger ships in `decon/`; hash-set enforcement lands in v4.5 — see §7.)

| | |
|---|---|
| **Artifact** | ~2.5 GB of pointers (roaring bitmaps + u8 weights/scores + shard manifests), no text |
| **Mixture** | 6 slices — Web-quality 25% · PDFs 20% · Code 20% · Web-diversity 20% · Math 10% · Synthetic reasoning 5% |
| **Sizes** | 3 nested levels with identical shares: **L1 500B** (1–3B models) ⊆ **L2 1.5T** (7B–35B-A3B) ⊆ **L3 3T** (100B+ active MoE) |
| **Languages** | **1,000+ human languages included** — every FineWeb-2 language is gated by its **own real tuned LID threshold** (1,929 per-language thresholds extracted from the FineWeb-2 repo configs, `build/lang_table.json`), with the 9 card-verified canary languages at tier-1 |
| **Code** | 713 programming languages, pop-gated, license-allowlisted, per-language floors |
| **Build cost** | $0 — one click on GitHub Actions, ~2–4 h, deterministic, metadata-only (never reads text) |
| **License** | **MIT** for the entire index + pipeline; every source ODC-BY 1.0 / CC-BY-4.0 — zero gated repos, zero restricted-redistribution terms |
| **Integrity** | 13 pass-0 probes with defined fallbacks, 9 validation gates, HF per-file SHA256, 65-claim ledger with three live-verification rounds + the 2026-12-27 live Actions execution round |

Sources of truth: [`registry.json`](registry.json) (machine-readable spec) · [`VERIFICATION.md`](VERIFICATION.md) (claim ledger, 65 claims + live rounds) · [`RUNBOOK.md`](RUNBOOK.md) (build runbook) · [`loader.py`](loader.py) (reference loader).

---

## 1. Why a pointer index?

Every serious pretraining run in 2026 assembles the same way: start from a handful of excellent open corpora (FineWeb-Edu, FinePDFs, The Stack, DCLM, FineMath...), apply filters, dedup, decontaminate, mix in fixed ratios, then train. That work is duplicated thousands of times, and the result is rarely reproducible.

PointerMix does that work **once, deterministically, and without moving any text**. The dataset ships:

- `keep.roaring` — the exact row indices to keep in every source shard (one roaring bitmap per shard, local indices; the filter decisions, frozen);
- `scores.u8.shards` — the native quality score of every kept row, one zstd u8 blob per shard (drives level views and trainer-side anneal/entropy ranking);
- `weights.u8.shards` — the sampling/upweight factor for L3 (FineWeb-2-style rehydration, capped ×1.6), one zstd u8 blob per shard;
- `shards.parquet` — shard manifests (paths, row-group maps, byte sizes) so a trainer reads **only the pointed row-groups**: ~12 TB raw / ~3.6 TB zstd for L3 instead of the full ~30 TB pool.

![You ship 2.5 GB, not 30 TB](assets/storage.png)

You get a bit-exact, auditable, one-line-import mixture. Anyone can re-derive any level, inspect every decision, or swap a slice — and the whole index rebuilds for free on GitHub Actions.

## 2. The mixture — 6 slices, 3 nested levels, identical shares

![Mixture](assets/mixture.png)

Every source is ranked by its native quality score; each level takes the top-N prefix that satisfies the level budget. Levels are views of one keep-set — L1 ⊆ L2 ⊆ L3 by construction (gate G4 tests this bitwise).

| # | Slice | Share | L1 (500B) | L2 (1.5T) | L3 (3T) | Primary source | Secondary |
|---|-------|-------|-----------|-----------|---------|----------------|-----------|
| 1 | Web (quality) | 25% | 125B | 375B | 750B | FineWeb-Edu (score≥3 pool, 1.3T) | — |
| 2 | PDFs | 20% | 100B | 300B | 600B | FinePDFs-Edu (350B+, 69 langs) | FinePDFs gap-fill (250B, L3 only) |
| 3 | Code | 20% | 100B | 300B | 600B | Stack-Edu + Stack-v3-train + Nemotron-Code-v3 | — |
| 4 | Web (diversity) | 20% | 100B | 300B | 600B | DCLM-Baseline (300B) | FineWeb-2 (268B) + FineWiki (32B) |
| 5 | Math | 10% | 50B | 150B | 300B | FineMath family bands (58.1B) | MegaMath-web flex (227.2B) + OpenWebMath (14.7B) |
| 6 | Synthetic reasoning | 5% | 25B | 75B | 150B | Nemotron-Pretraining-Specialized (RQA + Math-Textbooks + InfiniByte) | — |

Level sums: **500 / 1500 / 3000 — exact.** Weight rule: below L3 all weights are 1.0 (pure top-N); L3 applies baked upweights (≤ ×1.6).

The shares sit inside the published envelope of frontier open mixes: Llama 3 (~50% knowledge / 25% math+reasoning / 17% code), OLMo 3 / Dolma 3 Mix (higher code+math), Nemotron 3 (single-phase, synthetic reasoning). PointerMix keeps knowledge-bearing slices at 65%, math+synthetic reasoning at 15%, code at 20% — a post-training-optimized base.

## 3. Sizes for any model — L1 / L2 / L3

![Levels](assets/levels.png)

| Level | Tokens | Use | Realization |
|-------|--------|-----|-------------|
| **L1** | 500B | 1–3B dense validation runs (a 50B smoke cut is the trivial further prefix) | top-N prefix per source |
| **L2** | 1.5T | 7B dense / 35B-A3B MoE production | top-N prefix per source |
| **L3** | 3T | 100B+ active MoE production | full keep-set with baked upweights |

For each source the loader ranks kept rows on `(native score desc, row_idx asc)` and prefix-cuts at the level budget; demand-table sources (FineWeb-2 tiers) scale per-language quotas proportionally, which keeps every level a strict subset (bitwise-testable). Every fallback (code pop-tier ladder, prefix backfills) is monotone on the same rank keys, so **nesting survives every downgrade** the build may take.

**Entropy re-reading** (trainer-side): documents in code/math/synth slices with reads < 4, ranked by reducible entropy gain (h_ref − h_t; reference model refreshed every 100B tokens on a 1% sample). Max 4 reads. Replaces hard phase transitions; ~1.3× effective tokens (3T unique → ~3.9T effective). Exposure sanity: baked weight ≤ 1.6 × reads ≤ 4 = 6.4× total, far under the 15–20× overfitting threshold. No baked anneal tail — a Nemotron-style anneal stays derivable trainer-side from the shipped `scores.u8` files.

## 4. Sourcing & filtering — per slice

### 4.1 Web (quality) — FineWeb-Edu v1.1 (ODC-BY 1.0)

Score≥3 pool (1.3T tokens; the v1.1 card reports 1.53B rows / 5.4T tokens at score≥2 → mean ≈ 3.5k tokens/doc). Snapshots current through CC-MAIN-2025-26 (v1.4.0). English is not propella-annotated — the dataset's own 0–5 educational scores are embedded per row (`score` float, `int_score` int).

- **Keep:** `int_score ≥ 3`; length gate via the shipped `token_count` column: 250–25,000 tokens ≈ 1k–100k chars (stub/boilerplate floor; long-form capped — the PDF slice carries long documents). The token gate is what makes this buildable blind: a character length is not available without reading text, `token_count` is.
- **Rank:** `int_score desc, row_idx asc`; level thresholds ≈ 4.05 / 3.60 / 3.30 (measured exactly in pass 1 and pinned in `build_log.json`)
- **Dedup/decon:** sources ship pre-deduplicated upstream (FineWeb-Edu minhash); cross-source URL dedup and benchmark decon are ledger-pinned for v4.5 (v4.4 keeps pass-1 strictly metadata-only — see §7)
- Weights 1.0 everywhere

### 4.2 PDFs — FinePDFs-Edu + FinePDFs gap-fill (ODC-BY 1.0)

- **FinePDFs-Edu** (`HuggingFaceFW/finepdfs-edu`, 350B+ tokens, 69 languages): used **as-released, not re-filtered** (pre-filtered per language by Qwen3-235B-annotated classifiers). Per-record `fw_edu_scores`, `minhash_cluster_size`, `url`, `token_count`. L1 = top 100B, L2 = top 300B (prefix cuts on `fw_edu_scores`), L3 = full 350B.
- **FinePDFs gap-fill** (`HuggingFaceFW/finepdfs`, ~3T pool, 475M docs, 1,733 languages) — **L3 only, 250B**, rows outside Edu by construction:
  - **Tier 1** (annotated languages, by design): `quality ≥ good` ∧ `educational ≥ moderate` — the per-document propella join is deferred with v4.4's metadata-only pass 1 (5.9B-row annotation corpus); T1 languages fall through to T2/T3 in this build
  - **Tier 2** (remaining Edu-classifier languages): `fw_edu_scores ≥ 2.5` (below-Edu band)
  - **Tier 3** (~1,664 languages, no annotations): deterministic 25% sample (xxhash-seeded) of each language's docs — PDF provenance is the implicit quality filter
  - **Caps:** English ≤ 30% of gap-fill (deterministic, in-gate); never drain more than 25% of any low-resource language's pool. Not applied to code (percentile caps on repos would destroy Python/JS).

### 4.3 Code — Stack-Edu anchor + Stack-v3 volume + Nemotron-Code-v3

| source | L1 (100B) | L2 (300B) | L3 (600B) |
|--------|-----------|-----------|-----------|
| **Stack-Edu** (`HuggingFaceTB/stack-edu`, 125B pool, 15 langs, float scores) | score ≥ 4.5 (30B) | score ≥ 4.0 (55B) | score ≥ 3.5, ×1.4 on ≥4.5 → 102B exposure |
| **Stack-v3-train** (`HuggingFaceCode/stack-v3-train`, 3.6T pool, 173M repos, 713 langs, Aug-2025) | stars ≥ 200 (45B) | stars ≥ 25 (170B) | stars ≥ 5, ×1.3/×1.6 upweights → 299B exposure |
| **Nemotron-Pretraining-Code-v3** (`nvidia`, 173B, 41 langs, CC-BY-4.0) | first 25B | first 75B | full ×1.15 → 199B |

Stack-v3 gates are **metadata-only** (`files[].content` never read): `is_fork=false`, `is_vendor=false`, `num_files≥3`, `stars≥5`, repo ≤ 10 MB, ≤ 10k files, permissive license allowlist (ScanCode `license_type`), dominant-language bucketing with top language ≤ 25% of allocation, 20M-token floors for languages with ≥1B pools. Probe **P12** measures the pop-tier pools at pass 1 (pre-measure estimate: 173M repos × 15–25% gate survival × 16k–45k tok/repo → stars≥5 pool est. 300–700B vs 225B need; the v3 crawl already skipped forks with <5 stars). Fallback ladder if a tier is short: stars thresholds relax 200→100 / 25→15 / 5→2, residual backfill from Nemotron-Code-v3's prefix (monotone, nesting preserved); documented last resort `stack-v3-full` (224M repos, 770 langs, requires a PII pass).

Dedup: `content_id` SHA-1 join across all three sources. Near-duplicates across the 2023/2025 snapshots are accepted and documented.

### 4.4 Web (diversity) — DCLM + FineWeb-2 + FineWiki

- **DCLM-Baseline-1.0** (`mlfoundations`, **CC-BY-4.0** — commercial use is fine), ~3.02B rows / ~4T-token EN pool, per-row fasttext score column (blind-buildable). Gates: ≥ 0.022 (L1, 45B) / ≥ 0.019 (L2, 140B) / ≥ 0.017 (L3, 300B); exact quantiles measured in pass 1 (probe P9). The DCLM paper's own recipe keeps the top ~10% by the OH-2.5+ELI5 classifier — these thresholds are consistent with that practice. Cross-source URL dedup vs web_quality is deferred to v4.5 (§7).
- **FineWeb-2** (`HuggingFaceFW/fineweb-2`, 20TB pool, 5B docs, **1,320 parquet-available language configs live-measured**; ODC-BY) — **268B at L3** (tier-1 240 + tier-2 28):
  - **tier-1** — the 9 card-verified canary languages (arb, zho, fra, hin, rus, swh, tel, tha, tur): per-language gate on the shipped `language_score` column against **each language's own tuned LID threshold** — extracted from the FineWeb-2 repo's per-language configs (`build/lang_table.json`, 1,929 GlotLID codes); score lands mid-band
  - **tier-2** — ~1,300 remaining pairs: same per-language real thresholds; proportional budgets, floors ~15M/pair
  - Every per-language quota scales proportionally with the level budget → levels stay nested. **FineWeb-2 minhash-cluster re-hydration weights are baked into pointer weights** (the dataset's documented up-sampling curve: cluster N → ×N for N≤3, ×3 for N=4, ×5 for N<100, ×8 for N<1000, ×1 for N≥1000).
- **FineWiki** (`HuggingFaceFW/finewiki`, 43.1M rows): native-metadata keep (encyclopedic anchor, weight ×1.0–1.2), pool-capped 32B.

### 4.5 Math — the license-clean ladder (300B at L3)

**Where this slice comes from — and why it changed on 2026-12-27.** The math sources were originally drawn from NVIDIA's *Nemotron Math & Reasoning* HF collection (22 entries, swept entry by entry; the only pre-training-format corpus there was `Nemotron-CC-Math-v1`, with `Nemotron-Math-v2` as reasoning seed). **Both were removed on license grounds:** NVIDIA's data agreements restrict redistribution below The-Stack level, which conflicts with PointerMix's open-redistribution requirement (`Nemotron-CC-Math-v1` was additionally gated, with a Phi-4-inheritance clause). A deep Hub sweep replaced them with an **all-ODC-BY ladder — every source ungated, every card license-verified live on 2026-12-27**:

| source | role | license |
|---|---|---|
| **`HuggingFaceTB/finemath`** — finemath-4plus (9.6B) / finemath-3plus ==3 band (24.4B) / infiwebmath-4plus (8.5B) / infiwebmath-3plus band (12.0B) | **quality anchor** — classifier-graded educational math (Llama-3.1-70B-guided pipeline, MinHash-LSH dedup); its 4+ core was the best open math pretraining corpus before the Nemotron corpus appeared | ODC-BY 1.0 |
| **`open-web-math/open-web-math`** (14.7B / 6.3M docs) | headroom filler + corpus diversity under the anchor (previously dropped as *anchor* — a 14.7B pool cannot fill 100–250B roles — now included at weight 1.0) | ODC-By 1.0 |
| **`IFM/MegaMath`** `megamath-web/` (279B pool; 80B synthetic excluded; org renamed from LLM360, live-verified) | flex filler — absorbs rounding so the slice lands on exactly 300B | ODC-BY 1.0 |

Considered and excluded: `nvidia/Nemotron-CC-Math-v1` (133B, ICLR 2026 — the strongest open math corpus on raw quality, excluded purely on redistribution terms), `TIGER-Lab/MathPile` (non-commercial), `EleutherAI/proof-pile-2` (mixed arXiv licenses). The rest of the Nemotron collection, entry by entry:

| collection entry | verdict | why |
|---|---|---|
| Nemotron-Math-Proofs-v1/v2, Nemotron-SFT-Math-v4, AceReason-1.1-SFT, OpenMathReasoning, OpenMathInstruct-1/2 | rejected — SFT-format | Chat/instruction or long-CoT post-training rows; excluded by the design rule *"pretraining carrier of reasoning — post-training reasoning data excluded"*. (OpenMathReasoning in particular is superb — for SFT, not for a pretraining mix.) |
| Nemotron-PrismMath, AceReason-Math, Nemotron-RL-math-*, Nemotron-RL-ReasoningGym-v1, Nemotron-Cascade-RL-Math, Nemotron-Research-GooseReason-0.7M, Nemotron-CrossThink, OpenMath-GSM8K/MATH-masked | rejected — RL-format | RL prompt/verifier sets; not pretraining text. |
| Nemotron-Math-HumanReasoning | rejected — SFT-format, 250 rows | Trace collection, orders of magnitude too small for a pretraining role. |

L3 composition (exactly 300B):

| source | pool | L3 contribution |
|--------|------|-----------------|
| FineMath family — 4+ bands ×1.2 (9.6B + 8.5B), ==3 bands ×1.0 (24.4B + 12.0B) | 54.5B | **58.1B** |
| OpenWebMath (row-order prefix, ×1.0) | 14.7B | 14.7B |
| MegaMath `megamath-web/` flex filler (×1.0) | 279B | 227.2B |

Total: exactly 300B exposure. Levels: L1 = top-50B prefix of the FineMath family (weight 1.0); L2 = family full (54.5) + OpenWebMath (14.7) + MegaMath prefix (80.8) = 150B; L3 = 300B. All take/pool ratios ≤ ×1.2 (global cap ×1.6 respected); levels stay strictly nested. In-slice math-vs-math near-duplicate overlap (CC-derived) is inherited upstream from the sources' own dedup and is not re-processed in v4.4.

### 4.6 Synthetic reasoning — Nemotron-Pretraining-Specialized-v1 (150B)

Restored by design decision (grounded in NVIDIA's own Nemotron 3 usage of exactly these subsets); subset selection via `metadata.category`, filterable blind. All three selected subsets are **CC-BY-4.0**:

| subset | pool | take |
|--------|------|------|
| Nemotron-Pretraining-RQA (long-form STEM reasoning QA) | 134.6B | 134.6B |
| Nemotron-Pretraining-Math-Textbooks | 25.1B | top 14B |
| Nemotron-Pretraining-InfiniByte-Reasoning | 19.4B | 1.4B |

Rejected from the same repo: Scientific-Coding (**GFDL-1.3**), Wiki-Rewrite (CC-BY-SA share-alike), STEM-SFT (instruction-style rows excluded). No instruction or thinking-trace rows ship. Levels: L1 = 25B, L2 = 75B (row-order prefix cuts).

## 5. Language coverage

### Human languages

| tier | languages | data | quality signal |
|------|-----------|------|----------------|
| Tier 1 (card-verified canaries) | arb, zho, fra, hin, rus, swh, tel, tha, tur — the languages the FineWeb-2 paper itself validated end-to-end | fineweb-2 tier-1 (240B) | each language's **own real tuned LID threshold** (FineWeb-2 repo configs), applied on the shipped `language_score` column |
| Tier 2 (per-language gates) | ~1,300 remaining parquet-available pairs — zh-adjacent majors, long tail, all scripts | fineweb-2 tier-2 (28B, floors ~15M) | same real per-language thresholds; deterministic budgets |
| Long tail | ~1,664 finepdfs languages | finepdfs tier-3 (250B, ≤25% per-language drain) | fw_edu_scores bands + 25% deterministic sample; PDF provenance |
| Total | **1,320 parquet-available web language-configs over 1,000+ languages (live-measured) ∪ finepdfs' live-measured 1,733 language configs ≈ 2,000+ language/script variants** | | |

**Every language ships under its own measured gate.** The per-language quality thresholds are real measured values: `build/lang_table.json` carries the **1,929 real tuned LID thresholds extracted from the FineWeb-2 repository's per-language configs** (`configs/{iso3}_{script}.yml`, one per language, individually tuned by the FineWeb-2 team) — each row is gated against its language's own published threshold, not a one-size global value. The propella 18-property per-document annotation join (a 5.9B-row corpus) is deferred with v4.4's metadata-only pass 1; when its released coverage grows, the join plugs into the same tier structure without touching level budgets.

Honest framing: roughly 300–500 languages get ≥1B dedicated tokens; languages under 100M tokens get script/grapheme and surface competence, not fluency. The 9 canary languages plus ~300 majors carry the multilingual load — and because every gate is per-language and data-driven (never a hard-coded list), annotation releases growing changes nothing structurally. That is what "covers all human languages, to the point that makes sense" looks like at 3T scale, and every allocation is auditable and re-mixable.

### Programming languages

**713 programming languages** (Stack-v3-train) ∪ 41 (Nemotron-Code-v3) ∪ 15 (Stack-Edu). Python/JS/TS/Java/C++/Go/Rust ride the Stack-Edu float-score anchor and pop-gated repos; every language with a ≥1B-token pool gets a 20M-token floor; no percentile caps (they would gut the major languages); top language ≤ 25% of slice allocation.

## 6. What this instills in a model

| capability | primary carriers |
|------------|------------------|
| World knowledge, natural prose (EN) | FineWeb-Edu 750B + DCLM 300B + FineWiki 32B |
| Long-document knowledge, textbooks, science PDFs | FinePDFs-Edu 350B + gap-fill 250B |
| Multilingual competence | FineWeb-2 268B + FinePDFs multilingual tiers + FineWiki |
| Software engineering, 713 languages | Stack-Edu 102B exposure + Stack-v3 299B + Nemotron-Code 199B |
| Mathematical reasoning, LaTeX, derivations | FineMath/InfiWebMath bands 58.1B + MegaMath-web 227.2B + OpenWebMath 14.7B |
| Long-form reasoning structure (latent, SFT/RL activates it) | RQA 134.6B + Math-Textbooks 14B + InfiniByte 1.4B |

Sizing sanity: 104B-active × 20 = 2.08T Chinchilla-optimal; 3T unique tokens is above optimal by design, and entropy re-reading lifts effective tokens to ~3.9T (~37 effective tokens/param). Post-training wins the rest — that is the point of a post-training-optimized base.

## 7. Deduplication, decontamination, integrity

- **Dedup:** every source ships pre-deduplicated upstream (FineWeb minhash, Stack language-agnostic MinHash Jaccard ≥ 0.7, FinePDFs global, FineWeb-2 per-language global). Cross-source URL dedup and `content_id` joins are **deferred to v4.5** — v4.4's pass 1 is strictly metadata-only and does not carry the url column; near-duplicate overlap between the 2023/2025 stack snapshots is documented and accepted. The deferral is recorded in `build_log.json` (`policy_overrides`).
- **Decontamination (G5):** the 2026 benchmark suite — MMLU, MMLU-Pro, GSM8K, MATH, AIME 2022–2025, AGIEval, GPQA, HumanEval, MBPP, BigCodeBench, LiveCodeBench, ARC, HellaSwag, TriviaQA, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ, NQ — is **pinned in [`decon/benchmarks.json`](decon/benchmarks.json)** with canonical locations; hash-set enforcement (URL-keyed) ships in **v4.5** together with the url column restore. Gate G5 enforces the honest state machine: the build either applied the filter, or must carry an explicit deferral plus the ledger — a silent "zero overlap" claim fails the gate. 13-gram decon stays trainer-side (Llama 3 practice).
- **Integrity:** HF publishes a per-file SHA256 for every source parquet (authoritative); pass 3 pings every pointed shard (HEAD + footer row count, 100% required); the loader spot-audits resolved rows against file hashes. No per-row hashes shipped — they would require reading text and triple the bundle size.

## 8. Pointer file schema (~2.5 GB)

```
pointermix/
├── registry.json                  # machine-readable spec (this card's source of truth)
├── slices/<slice>/
│   ├── shards.parquet             # shard path, n_rows, row-group map, xxhash64, bytes
│   ├── keep.roaring               # per-shard LOCAL row-index bitmaps (the pointers; PMXK container)
│   ├── weights.u8.shards          # L3 weight per kept row (factor x10), per-shard u8 blobs, only where baked weights exist
│   └── scores.u8.shards           # native score subset, per-shard u8 blobs, only where native scores exist
├── decon/                         # 2026 benchmark ledger (hash enforcement ships in v4.5)
├── policy/                        # filter predicates as code
├── loader.py                      # reference loader (realize L1/L2/L3 + rehydrate)
├── build_log.json                 # pinned thresholds, probe outcomes, measured byte counts
└── VERIFICATION.md / RUNBOOK.md
```

Pointer = `(slice_id, shard_idx, row_idx)`; slice-constant metadata (repo, revision, license, gates) lives in `registry.json`. **Nothing in this dataset contains text.** Score encoding: 0–5 integer scores scale ×51; float scores log-quantize over each source's observed range; stack-v3 stars log-quantize (`u8 = 42.5·log10(stars+1)`, the pop-tier rank key); constants pinned in `build_log.json`; 0 = unscored. A flat `(level, source_id, row_index, weight)` parquet is derivable via `build/src/export_flat.py` if you prefer that format. Kept-row model (v4.1, math rebalanced in v4.3): **~1,304M rows** — bitmaps 0.46 GB + weights 0.68 GB + scores 1.03 GB + manifests 0.2 GB ≈ 2.4 GB raw, 2.0–2.6 GB after zstd (gate G7 ≤ 3 GB).

## 9. Using PointerMix

```python
from loader import PointerMix

pm = PointerMix("IO-AIR/PointerMix")          # registry + bitmaps + manifests
index = pm.realize("L2")                         # dict[slice -> list of (shard, row_idx, weight)]
for doc in pm.iterate(index, slice_filter={"code", "math"}):
    tokens = tokenizer(doc["text"])              # text rehydrated from pointed row-groups only
    # weight already applied for L3; re-read logic (entropy) goes here
```

- **Rehydration cost (one-time, trainer-side):** ~12 TB raw / ~3.6 TB zstd from pointed row-groups only (L3).
- **Weight semantics:** `weights.u8` apply at L3; L1/L2 views clamp to 1.0 (pure top-N).
- **Anneal:** none baked. Derive a Nemotron-style high-quality anneal trainer-side from `scores.u8` (top-score rows per slice).
- **Swap-a-slice:** edit `registry.json` shares, re-run `build/src/emit.py` — minutes, not days.

## 10. Validation gates (all must pass before publish)

| gate | check |
|------|-------|
| G1 | per-level per-slice token sums ≈ 500 / 1500 / 3000 (±5%, pinned tokens-per-row × measured plan) |
| G2 | pool-constraint audit ALL PASS (18/18 checks, `scripts/mix_v4_levels.py`) |
| G3 | every bitmap row index < source n_rows (pass-0 footers) |
| G4 | nesting: L1 ⊆ L2 ⊆ L3 bitmaps, per slice (bitwise) |
| G5 | decontamination state machine: filter applied, OR explicit deferral + the pinned benchmark ledger in `decon/` |
| G6 | 0.1% audit sample opened and read; junk rate below threshold per slice |
| G7 | bundle ≤ 3 GB compressed (expect 2.0–2.6 GB) |
| G8 | 100% pass-3 pings: shards exist, row counts align |
| G9 | within-level uniqueness (no (slice,row) repeated except via baked weight) |

Plus 13 pass-0 probes (P1–P13), each with a defined fallback — a probe failure downgrades the affected slice policy and logs it; it never aborts the build. Training-time checks: L1 1B-model run vs SmolLM3-1B baseline; re-read docs show >20% loss reduction on second pass; FineWiki PPL ratio < 50× (717× is the pure-high-quality failure mode); 5 tier-3 languages spot-checked for OCR garbage < 5%; 1,000 random pointers resolve and match file hashes. The shipped loader, emitter, exporter and gate validator are exercised end-to-end on a synthetic micro-bundle in `scripts/fixture_test.py` before any real build — it caught and fixed three real bugs in v4.1 (length-gate buildability, u8 hash encoding, global-vs-local row indexing).

## 11. Licensing

PointerMix itself is **MIT-licensed — the entire index** (registry, shard manifests, roaring keep-bitmaps, u8 weights/scores, reference loader) **and the entire build pipeline** (filter policies, probes, scanners, emitters, gate validators, GitHub Actions workflows): see [`LICENSE`](LICENSE). It is metadata only, not a derivative of any source's text. Pointers instruct *your* loader to read the sources under their own licenses; you rehydrate from the source repos directly. Re-mixing, re-hosting, or building a commercial model on the index is unrestricted.

| source | license |
|--------|---------|
| FineWeb-Edu / FineWeb-2 / FineWiki / FinePDFs / FinePDFs-Edu / FineMath (+InfiWebMath configs) / MegaMath-web / OpenWebMath | ODC-BY 1.0 (+ Common Crawl ToU) |
| DCLM-Baseline-1.0 | CC-BY-4.0 |
| Stack-Edu / Stack-v3-train | ODC-BY 1.0 distribution + per-file/per-repo attribution (ScanCode); permissive allowlist enforced by policy |
| Nemotron-Pretraining-Code-v3 | CC-BY-4.0 |
| Nemotron-Pretraining-Specialized-v1 (selected subsets) | CC-BY-4.0 |
| propella-annotations | CC-BY-4.0 |

No NC-licensed, GFDL, or share-alike text enters the selection. **Since the 2026-12-27 license decision, no restricted-redistribution license enters it either** — the math ladder is all-ODC-BY (NVIDIA's CC-Math and Math-v2 were removed precisely because their data agreements restrict redistribution).

## 12. Personal and sensitive information

Sources ship as-released: Stack-v3-train includes StarPII redaction; the FineWeb/FinePDFs family guarantees nothing beyond their own pipelines. If your deployment requires stricter PII scrubbing, run a PII pass trainer-side on rehydrated text (the pointed row-groups make this cheap). The documented `stack-v3-full` escape hatch is **not PII-redacted** — any use of it requires a PII pass first.

## 13. Build & reproducibility

![Pipeline](assets/pipeline.png)

Four passes, all on free GitHub Actions, deterministic and resumable per shard — the build **never reads document text** (metadata column projection only; a 0.1% audit sample is the sole exception). The **one-click path**: run the `pointermix` workflow (`build/workflows/pointermix.yml`) with your target repo as input — it chains preflight (fixture + validators) → **card-publish** (token identity + source-reachability check that fails loud in minute 3, not hour 6, then uploads the card so the dataset page goes live on HF within minutes) → pass 0 → plan → pass-1 matrix → pass 2 → pass 3 → gates → publish (the pointer bundle lands after G1–G9 pass and `BUILD_STATUS.md` flips to COMPLETE) in a single Actions run; the target repo's namespace is auto-resolved from `HF_TOKEN`, so the dataset always lands under the token owner's account. The only prerequisite is an `HF_TOKEN` Actions secret (write scope) — **every source is public and ungated; there are no license-acceptance steps left** (2026-12-27 license decision). The per-pass files (`p0_probe.yml` … `p4_publish.yml`) remain available for targeted re-runs:

| pass | what | time |
|------|------|------|
| 0 | parquet footers via HTTP range requests (schema pin) + probes P1–P13 | ~20 min |
| 1 | metadata column projection per slice (**v2.1-slim: ~0.25 TB total** — only policy-consumed columns; text columns never fetched) | ~1 h on 20 jobs |
| 2 | predicates + weights → bitmaps, weights, scores, manifests | minutes |
| 3 | HEAD + footer row-count pings on every pointed shard | minutes |

Wall clock **~2–4 hours end to end, $0**. Every chunk keyed by (source revision hash, slice, chunk-id, policy hash); sampling seeded via xxhash — re-runs reproduce bit-exactly. Full instructions: [`RUNBOOK.md`](RUNBOOK.md); workflow skeletons in `build/workflows/`, source modules in `build/src/`.

## 14. How PointerMix compares

| | FineWeb-Edu | FinePDFs-Edu | DCLM-Baseline | Dolma 3 Mix | **PointerMix** |
|---|---|---|---|---|---|
| artifact class | text (1.3T, EN web) | text (350B, 69-lang PDFs) | text (3.8T, EN web) | text (5.9T mixture) | **pointer index → any level, on demand** |
| slices covered | 1 | 1 | 1 | 5 | **6 (web, pdf, code, math, multilingual, synth)** |
| human languages | 1 (EN) | 69 | 1 (EN) | ~30 | **1,320 configs / 1,000+ langs, every language under its own real tuned gate (1,929 thresholds from the FineWeb-2 configs)** |
| code languages | 0 | 0 | 0 | ~15 | **713** |
| sizes | fixed | fixed | fixed | fixed + dolmino | **L1 500B / L2 1.5T / L3 3T, nested views** |
| license | ODC-BY | ODC-BY | ODC-BY | mixed (incl. NC components) | **all-permissive selection (ODC-BY / CC-BY only), no NC/GFDL/SA, no restricted-redistribution terms; MIT index + pipeline** |
| reproducible build | partial (code released) | partial | partial | partial | **full: $0, ~2–4 h, deterministic, metadata-only, 9 gates + 13 probes** |
| storage to host | ~11 TB | ~1 TB | ~3 TB | ~14 TB | **~2.5 GB** |

PointerMix does not compete with these corpora — it **composes** them into the mixture frontier papers converged on, and ships the composition as a first-class, auditable artifact.

## 15. Limitations and biases

- **English-heavy by construction** (65% knowledge-bearing slices are EN-dominated); multilingual competence is real but second-class — that matches every published frontier mixture in this size class.
- **Synthetic slice (5%)** is model-generated (Qwen3/QwQ/DeepSeek-R1/Phi-4-class); it creates latent reasoning structure, carries model biases, and no instruction/thinking rows ship — but it is not organic text.
- **Popularity ≠ quality** for code: stars gate for substance, not correctness; per-file quality inside repos is unfiltered beyond ScanCode allowlisting.
- **Per-language annotation depth** is real but tiered: FineWeb-2 ships individually-tuned thresholds for all 1,929 language codes (`build/lang_table.json`, extracted from the FineWeb-2 repo configs — real tuned values); the 9 canary languages are card-validated end-to-end, the rest inherit tuned per-language gates. The propella 18-property per-document join (5.9B rows) is deferred to v4.5 — the tier structure absorbs it without touching level budgets.
- **Low-resource long tail** gets surface competence, not fluency (see §5).
- **Token counts are byte-estimates** (~4 bytes/token) until pass 1 measures the real distributions; the build scales to measured values and logs them.
- **License surface is intentionally boring**: every source is ODC-BY or CC-BY (2026-12-27 decision); no model-license clauses, no gated repos, no pass-0 license re-reads left in the critical path.

## 16. Changelog

- **v4.4.1 (2026-12-28) — slim pass-1 + real per-language gates + honest gate semantics.** Scan v2.1-slim projects **only the columns the policies actually consume** (id/url/unused-score mirrors/stack-v3 `files`/synth `uuid` dropped): ~80% of fetched bytes gone, wall clock 6–8 h → ~2–4 h, fleet proof: first slim chunks complete in minutes. FineWeb-2 rows now gate on **each language's own real tuned LID threshold** — 1,929 thresholds extracted from the FineWeb-2 repository's per-language configs ship as `build/lang_table.json`, and the minhash-cluster re-hydration weights ride the dataset's documented curve. Emit-side routing fixed (source-kind injection for the multi-source slices; stack-edu/stack-v3/nemotron gate ordering; math config-column banding) — the v4.3 emit path silently dropped fineweb-2/finewiki/owm/megamath/nemotron rows. **Gate honesty round:** G1 recalibrated on pinned tokens-per-row (levels close within ±3.1%); G5 rewritten as a state machine (applied OR explicit deferral + shipped ledger — silent zero-overlap claims now fail); decon/cross-source URL dedup and the propella per-document join are **explicitly deferred to v4.5** and recorded in `build_log.json:policy_overrides`. New card design system (5 cohesive assets). Mixture shares and level budgets unchanged (25/20/20/20/10/5; 500/1500/3000).
- **v4.4 (2026-12-27) — MIT edition.** PointerMix's own license changed **Apache-2.0 → MIT** for the **entire index** (registry, shard manifests, keep-bitmaps, weights/scores, loader) **and the entire build pipeline** (policies, probes, scanners, emitters, gate validators, Actions workflows) — metadata only, never a derivative of any source text; source licensing untouched (every selected source stays ODC-BY 1.0 or CC-BY-4.0). Card polish round: the language story is now explicit about **annotated vs sampled** (1,000+ languages *included*, 15 *annotated*, the rest *sampled* under universal gates — coverage is not bounded by annotation depth); stale references fixed (§14 license row drops the removed NVIDIA-ODL, §18 credits corrected — the math slice now comes from FineMath/InfiWebMath + OpenWebMath + MegaMath, not the Nemotron collection; citation bumped to v4.4); registry licensing block gained the missing OpenWebMath entry and explicit REMOVED notes for the two NVIDIA math sources. Mixture shares and level budgets unchanged (25/20/20/20/10/5; 500/1500/3000 — asserted by the validator). Claims 63–64 added to the ledger, the latter from the first live Actions execution: **preflight, card-publish (card went live on HF from the runner), pass-0 probes and plan all PASSED**; the pass-1 matrix then hit GitHub's hard 256-job cap (1,976 fine-grained chunks) — fixed with a balanced byte-weighted re-pack capped at 240 chunks (`scan.py MAX_MATRIX_JOBS`, verified on a realistic 24k-shard synthetic manifest, full shard coverage asserted) and re-validated (fixture + CLI smoke ALL PASS).
- **v4.3 (2026-12-27)** — **license-driven math-source swap (mixture shares and level budgets unchanged, asserted).** `nvidia/Nemotron-CC-Math-v1` and `nvidia/Nemotron-Math-v2` removed: NVIDIA data agreements restrict redistribution below The-Stack level (CC-Math-v1 was additionally gated with a Phi-4-inheritance clause). Replacement is an **all-ODC-BY ladder, live-verified the same day**: FineMath family anchor (54.5B pool, banded exposure 58.1B) + OpenWebMath (14.7B, previously dropped, now headroom filler) + MegaMath-web flex filler (227.2B of the 279B pool). L1/L2/L3 math budgets land exactly on 50/150/300B; all take/pool ratios ≤ ×1.2. Consequence: **zero gated sources and zero manual license-acceptance steps remain** — `gatecheck.py` now enforces "all sources public & ungated" and fails on registry drift; the `degrade_math` dispatch input was removed. Version bumped 4.2 → 4.3; validators, mix audit, probes (P6 → OpenWebMath pool, P11 → CC-BY re-confirm), sample paths, build-log estimates and this card all updated; preflight (validate_registry + mix_v4_levels + fixture test) re-run ALL PASS.
- **v4.2 (2026-12-26)** — live-verification round; **mixture shares and level budgets unchanged (asserted)**. Every source repo live-checked via the HF datasets-server API: MegaMath repo renamed `LLM360` → `IFM` (old repo 404s — registry fixed), stack-v3's exact row count (172,800,894) and Nemotron-Code's (146,323,609) confirmed live, finepdfs' 1,733 and finepdfs-edu's 69 language configs confirmed exactly, FineWeb-2 measured at 1,320 parquet-available configs, propella's released annotations measured at EN + 14 European (card's 55-language list not yet released — tier-1b is load-bearing for CJK and all non-European majors, which the measurement-driven design already guaranteed), Nemotron-Math-v2 measured at ~12.6B tokens (top of the estimate band), Nemotron-CC-Math-v1 discovered to be gated (documented: accept the gate before building), DCLM's datasets-server conversion found partial (the build reads the repo tree directly instead). Pipeline automation hardened to actually-one-click: the five pass workflows were invalid YAML (unquoted `${{ }}` in flow mappings; missing `plan` job) — all fixed and re-validated; `probe.py`/`scan.py`/`emit.py` gained the CLIs the workflows invoke; `ping.py` now merges the measured build log; `decon/benchmarks.json` and `policy/sample_paths.json` shipped; full verification suite re-run **ALL PASS**. Release polish: **Nemotron Math & Reasoning collection swept entry-by-entry** (22 entries → 2 pre-training-fit picks, see §4.5), math-seed pool updated to the P6 measured value in the mix audit, verifier expected-columns aligned with the live-documented schemas, dataset card rebuilt to the FineWeb/FineData standard with generated visuals (banner, mixture, levels, pipeline, coverage, math-slice, storage), authenticated source re-verification added, and repository security hardening (secrets only ever live in Actions secrets / local ignore-listed files — see §19).
- **v4.1 (2026-12-26)** — filtering/sourcing QC round; mixture shares unchanged. Fixed web_quality length gate (25k-char floor → 1k–100k; the old gate cut ~90% of the pool), score column naming (`int_score`), rebuilt the row model from measured per-source tokens/doc (964M → ~1,314M kept rows; bundle model per-slice, ~2.5 GB), aligned upweight cap to ×1.6 everywhere, added probes P12 (code pop-tier pools + fallback ladder + stack-v3-full escape hatch) and P13 (propella language set measured, tier-1b fallback for unannotated majors incl. CJK contingency), expanded the decon suite to the 2026 benchmark set, added explicit quota-monotonicity rules (nesting survives all fallbacks).
- **v4.0 (2026-12-26)** — levels edition: 3 nested levels with identical shares; OpenWebMath → Nemotron-CC-Math bands; synthetic slice restored (CC-BY-4.0 subsets only); DCLM license corrected to CC-BY-4.0; per-row hashing dropped (bundle 9.6 → ~2.5 GB).

## 17. Citation

```bibtex
@dataset{pointermix_v4_4,
  title     = {PointerMix: A 3T-Token Pretraining Mixture Shipped as a Pointer Index},
  author    = {PointerMix contributors},
  year      = {2026},
  version   = {v4.4},
  url       = {https://huggingface.co/datasets/IO-AIR/PointerMix},
  note      = {MIT-licensed pointer index over FineWeb-Edu, FinePDFs(-Edu), FineWeb-2, FineWiki,
               DCLM-Baseline, The Stack v3, Stack-Edu, Nemotron-Code/Specialized, MegaMath, FineMath,
               InfiWebMath, OpenWebMath and propella-annotations. No text shipped.}
}
```

## 18. Acknowledgements

PointerMix is an index over datasets built by many teams: Hugging Face (FineWeb-Edu, FineWeb-2, FinePDFs, FineWiki, The Stack v3, Stack-Edu, datatrove), mlfoundations (DCLM), NVIDIA (Nemotron open-data program — the CC-BY-4.0 Nemotron-Code-v3 and Nemotron-Pretraining-Specialized subsets power the code and synthetic-reasoning slices), IFM/LLM360 (MegaMath), HuggingFaceTB (FineMath, SmolLM ablations), OpenWebMath contributors, OpenEuroLLM (propella), AllenAI (OLMo/Dolma), Meta (Llama 3 mix disclosure) and the Common Crawl community. All credit for the underlying data belongs to them; all responsibility for the composition choices belongs to PointerMix.

## 19. Repository security & token handling

- **No secrets ship in this repository.** The full tree is continuously scanned for token patterns (`hf_…`, `github_pat_…`, `ghp_…`); the only allowed places for credentials are (a) GitHub **Actions secrets** (`HF_TOKEN`), read at build time via `${{ secrets.HF_TOKEN }}`, and (b) a local, ignore-listed file (`.secrets/`, `*.token`) that git never tracks.
- The workflows never echo secrets and never write them into logs or artifacts; `actions/upload-artifact` payloads contain metadata only.
- The HF token used to *publish* this dataset needs only **write scope on the target dataset repo** — nothing else. If you rotated or shared a token in chat while setting this up, **revoke it** (Settings → Access Tokens) and issue a fresh fine-grained one scoped to `metrics`/`write` on the single dataset repo.
- All 14 source repos are public and ungated (2026-12-27 license decision): no license acceptance is ever required, and `gatecheck.py` fails the build if any source suddenly reports `gated=True` (registry drift alarm).
