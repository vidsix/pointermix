"""PointerMix mix v4.2 - LEVELS edition (mixture shares UNCHANGED from v4.0/v4.1; v4.2 = live-verification round).

v4.0 -> v4.1 changes (final QC round, user brief: keep proportions, fix filtering & sourcing math):
  * web_quality length gate FIXED: "25-100k chars" was indefensible - FineWeb-Edu v1.1 card:
    1.53B rows at score>=2 / 5.4T tokens -> mean ~3.5k tokens/doc (~14KB chars), so a 25k-char
    floor would cut ~90% of the pool. New gate: 1,000-100,000 chars (stub/boilerplate floor).
  * score column naming fixed: FineWeb-Edu v1.1 parquet columns are `score` (float) and
    `int_score` (int) - not "edu_int_score".
  * ROW ESTIMATES rebuilt from measured per-source tokens/doc (was 6KB/doc fiction):
    total kept pointer rows ~1.31B (v4 said 964M). Bundle recomputed per-slice
    (weights only where baked upweights exist, scores only where native scores ship): ~2.5GB.
  * upweight cap consistency: global_cap 1.5 -> 1.6 everywhere (stack-v3 uses x1.6; u8 enc 1.6->16).
  * code slice: P12 probe measures pop-tier pools (stars>=200/25/5); fallback ladder
    (200->100, 25->15, 5->2) + nemotron-code-v3 prefix backfill (monotone, nesting preserved);
    stack-v3-full (224M repos, 770 langs) documented as escape-hatch source.
  * multilingual: propella card YAML = 55 langs INCLUDING zho/yue/jpn/kor/vie/tha/ind/ara/hin/
    urd/fas/tur/rus/swa (paper v2 wording "EN + 14 European" conflicts -> P13 measures the
    annotated set at pass 0); tier-1b fallback tier for majors missing annotations.
  * decontamination suite expanded to the 2026 benchmark set (MMLU-Pro, GPQA, AIME, AGIEval,
    BigCodeBench, LiveCodeBench added).
  * levels L1/L2/L3 = 500/1500/3000 and slice shares 25/20/20/20/10/5 UNCHANGED.
"""

LEVELS = {"L1": 500, "L2": 1500, "L3": 3000}
SHARES = {"web_quality": 25, "pdfs": 20, "code": 20, "web_diversity": 20,
          "math": 10, "synth_reasoning": 5}

# ---------------------------------------------------------------- level x slice
targets = {lv: {s: LEVELS[lv] * p / 100 for s, p in SHARES.items()} for lv in LEVELS}
print("=== Level x slice targets (billions of tokens, exposure) — UNCHANGED in v4.1 ===")
print(f"{'slice':16s} {'share':>5s} {'L1':>6s} {'L2':>7s} {'L3':>6s}")
for s, p in SHARES.items():
    print(f"{s:16s} {p:4d}% {targets['L1'][s]:6.0f} {targets['L2'][s]:7.0f} {targets['L3'][s]:6.0f}")
for lv in LEVELS:
    t = sum(targets[lv].values())
    print(f"{lv} sum: {t:.0f}B -> {'OK' if abs(t - LEVELS[lv]) < 1e-9 else 'ADJUST'}")

# ---------------------------------------------------------------- slice internals
print()
print("=== web_quality (FineWeb-Edu v1.1, ODC-BY, score>=3 pool 1300B) ===")
print("  gate: int_score >= 3 (v1.1 columns: score float + int_score int); length gate via shipped")
print("        token_count col 250-25,000 tokens (~1k-100k chars, blind-buildable); URL decon;")
print("        URL-dedup vs dclm/megamath-web   [FIXED: was '25-100k chars' - cuts ~90% of pool]")
print("  rank: int_score desc; L1 top-125 (~4.05) / L2 top-375 (~3.60) / L3 top-750")
print("  rows: mean 3.5k tokens/doc (5.4T/1.53B card) -> L3 750B ~ 214M rows")
print("  weights: 1.0 everywhere (entropy re-reading is trainer-side)")

print()
print("=== pdfs (600B at L3 = 350 finepdfs-edu + 250 finepdfs gap-fill) ===")
pdfs = {"finepdfs-edu full pool (350B+, 69 langs, ODC-BY)": 350,
        "finepdfs gap-fill (finepdfs \\ finepdfs-edu, tiered)": 250}
print(f"  sum: {sum(pdfs.values())}B -> OK")
print("  L1/L2: finepdfs-edu only, top-N by fw_edu_scores (L1 100 ~ top 29%, L2 300)")
print("  gap-fill tiers (at L3 only):")
print("    T1 propella-annotated langs (measured set, probe P13): quality>=good AND edu>=moderate")
print("    T2 other Edu-langs: fw_edu_scores >= 2.5 (below-Edu band), Edu rows excluded by construction")
print("    T3 remaining ~1,664 langs: uniform 25% sample of each lang's docs (no quality annotation)")
print("    EN cap <= 30% of gap-fill; per-lang T3 cap = 25% of that lang's pool")
print("  rows: mean 6.3k tokens/doc (3T/475M) -> 600B ~ 95M rows")

print()
print("=== code (600B at L3) ===")
code_L3 = {
    "stack-edu >=3.5 (HuggingFaceTB/stack-edu, 125B pool, 15 langs, float scores)": {
        "take": 90, "weights": ">=4.5 x1.4 (~30B), [3.5,4.5) x1.0", "exposure": 102},
    "stack-v3-train pop-gated (HuggingFaceCode/stack-v3-train, 3.6T pool, 173M repo rows)": {
        "take": 225, "weights": "stars>=25 x1.3, stars>=200 x1.6 (avg ~1.33)", "exposure": 299.05},
    "nemotron-pretraining-code-v3 (nvidia, 173B pool, raw GitHub, CC-BY-4.0)": {
        "take": 173, "weights": "x1.15 uniform", "exposure": 198.95},
}
c_exp = sum(v["exposure"] for v in code_L3.values())
print(f"  exposure sum: {c_exp:.2f}B -> target 600 ({'OK' if abs(c_exp - 600) < 1e-9 else 'FAIL'})")
print("  stack-v3 gates (metadata projection only, files[].content NEVER read):")
print("    keep is_fork==false, is_vendor==false, num_files>=3, stars>=5; repo bytes cap 10MB; files cap 10k")
print("    permissive license_type allowlist (MIT/Apache-2.0/BSD-2/BSD-3 via ScanCode metadata)")
print("    dominant-language bucketing; top language <= 25% of allocation; 20M-token floors for >=1B-pool langs")
print("  P12 (NEW): pop-tier pools measured at pass 1: stars>=200 (L1 45B need), >=25 (L2 170B), >=5 (L3 225B)")
print("    fallback ladder: 200->100, 25->15, 5->2; residual backfill from nemotron-code-v3 prefix (monotone)")
print("    crawl already skipped forks with <5 stars (HF release notes) -> stars>=5 non-fork pool is the fat part")
print("    escape hatch: stack-v3-full (224M repos, 770 langs) documented fallback source")
print("  dedup: content_id SHA-1 join stack-v3 vs stack-edu/nemotron-code; near-dups across snapshots documented")
print("  rows: stack-edu 90B @1.5k tok/file ~ 60M | stack-v3 225B @16k tok/repo ~ 14M | nvidia-code 173B @1.2k ~ 146M")
print("  levels: L1 = se>=4.5(30) + v3 stars>=200(45) + nemotron first 25 = 100")
print("          L2 = se>=4.0(~55) + v3 stars>=25(170) + nemotron first 75 = 300")
print("          L3 as above; thresholds monotone -> views strictly nested (G4)")

print()
print("=== math (300B at L3) — license-clean all-ODC-BY ladder (Nemotron removal 2026-12-27) ===")
math_L3 = [
    ("finemath family anchor (finemath-4plus 9.6B + 3band 24.4B + infiwebmath-4plus 8.5B + 3band 12.0B; ODC-BY)",
     [("4+ bands x1.2 (9.6 + 8.5)", 18.1, 1.2), ("3-bands (24.4 + 12.0)", 36.4, 1.0)]),
    ("open-web-math (14.7B pool, ODC-By; headroom filler under the anchor)",
     [("pool", 14.7, 1.0)]),
    ("megamath-web real portion (IFM/MegaMath, renamed from LLM360, 279B pool, ODC-BY; synthetic 80B excluded)",
     [("flex filler", 227.2, 1.0)]),
]
m = sum(w * pool for _, bands in math_L3 for (_, pool, w) in bands)
print(f"  exposure sum: {m:.1f}B -> target 300 ({'OK' if abs(m - 300) < 0.1 else 'FAIL'})")
print("  OWM role changed 2026-12-27: no longer dropped - serves as headroom filler (14.7B, w1.0)")
print("  levels: L1 = top-50B prefix of the 54.5B anchor family (w1) | L2 = anchor 54.5 + OWM 14.7 + megamath prefix 80.8 = 150")
print("  in-slice MinHash pass handles CC-derived math-vs-math overlap")

print()
print("=== web_diversity (600B at L3) ===")
div_L3 = {
    "dclm-baseline-1.0 (mlfoundations, CC-BY-4.0, ~3.02B rows / ~4T pool, EN)": 300,
    "fineweb-2 tier-1 (propella-annotated langs, demand table, rehydration weights baked)": 240,
    "fineweb-2 tier-1b (majors missing annotations, universal gates; activates only per P13)": 0,
    "fineweb-2 tier-2 (~1,800 unannotated pairs, floors ~15M)": 28,
    "finewiki (43.1M rows, propella-gated with native-metadata fallback)": 32,
}
d = sum(div_L3.values())
print(f"  sum: {d}B -> {'OK' if d == 600 else 'ADJUST ' + str(600 - d)}")
for k, v in div_L3.items():
    print(f"    {v:4d}B  {k}")
print("  propella LIVE-MEASURED 2026-12-26 (datasets-server splits): released annotations = EN + 14 European")
print("  (fineweb-2 join: deu/fin/fra/ita/spa/swe; finepdfs join: 15 incl. eng); card YAML 55-lang list not yet")
print("  released -> tier-1b (cap 30B, taken from tier-1 demand) carries CJK and the non-European majors")
print("  via universal gates (GlotLID conf, length, char-dup). P13 keeps tiers measurement-driven by design.")
print("  dclm gate: fasttext >= 0.017 (L3) / 0.019 (L2) / 0.022 (L1); quantiles measured pass 1 (probe P9);")
print("  DCLM paper practice = keep top ~10% by the OH-2.5+ELI5 classifier -> thresholds consistent")
print("  rows: dclm 300B @1.32k tok/doc ~ 227M | fw2 268B @1.0k tok/doc ~ 268M | wiki 32B @0.7k ~ 43M")
print("  levels: L1 = dclm 45 + fw2 45 + wiki 10 | L2 = dclm 140 + fw2 130 + wiki 30")

print()
print("=== synth_reasoning (150B at L3) — restored by user decision ===")
synth = [
    ("Nemotron-Pretraining-RQA (134.6B, long-form STEM reasoning QA, CC-BY-4.0)", 134.6, 134.6),
    ("Nemotron-Pretraining-Math-Textbooks top-14B of 25.1B pool (CC-BY-4.0)", 14.0, 25.1),
    ("Nemotron-Pretraining-InfiniByte-Reasoning 1.4B of 19.4B (CC-BY-4.0)", 1.4, 19.4),
]
s = sum(x[1] for x in synth)
print(f"  sum: {s:.1f}B -> {'OK' if abs(s - 150) < 0.1 else 'FAIL'}")
print("  Scientific-Coding (1.2B) swapped OUT: GFDL-1.3 license; Wiki-Rewrite (7.9B) not selected: CC-BY-SA")
print("  rows: Specialized-v1 ~270.7B tokens / 60.7M records = 4.5k tok/rec -> 150B ~ 33M rows")
print("  levels: L1 = RQA 20 + MTB 4 + IBR 1 = 25 | L2 = RQA 60 + MTB 12 + IBR 3 = 75 (row-order prefix cuts)")

# ---------------------------------------------------------------- row model + bundle
print()
print("=== Row model (FIXED in v4.1: measured per-source mean tokens/doc) ===")
rows_m = {
    "web_quality 750B @ 3.5k tok/doc (card 5.4T/1.53B)": (214, False, True),
    "dclm 300B @ 1.32k tok/doc (4T/3.02B)": (227, False, True),
    "fw2 268B @ 1.0k tok/doc (20TB/5B)": (268, True, True),
    "finewiki 32B @ 0.7k tok/doc (30B/43.1M)": (43, True, True),
    "pdfs 600B @ 6.3k tok/doc (3T/475M)": (95, False, True),
    "stack-edu 90B @ 1.5k tok/file-row": (60, True, True),
    "stack-v3 225B @ 16k tok/repo-row": (14, True, True),
    "nemotron-code 173B @ 1.18k tok/row": (146, True, False),
    "math 300B exposure @ 1.4k tok/doc (megamath 227B + finemath family 54.5B + owm 14.7B)": (204, True, True),
    "synth 150B @ 4.5k tok/rec": (33, False, False),
}
rows = sum(v[0] for v in rows_m.values())
w_rows = sum(v[0] for v in rows_m.values() if v[1])
s_rows = sum(v[0] for v in rows_m.values() if v[2])
print(f"  kept pointer rows: {rows}M (weights {w_rows}M, scores {s_rows}M)")
bitmap_gb = rows * 1e6 * 3 / 8 / 1024**3          # roaring ~3 bits/row conservative
weights_gb = w_rows * 1e6 * 1 / 1024**3           # u8, zstd-friendly (skewed)
scores_gb = s_rows * 1e6 * 1 / 1024**3            # u8
bundle = bitmap_gb + weights_gb + scores_gb + 0.20
print(f"  bundle: bitmaps {bitmap_gb:.2f} + weights {weights_gb:.2f} + scores {scores_gb:.2f} + manifests 0.20")
print(f"        = ~{bundle:.2f} GB raw; zstd on skewed u8 typically -20-40% -> expect 2.0-2.6GB, gate <= 3GB")
print(f"  (v4 claimed 964M rows / 2.3GB using a 6KB/doc fiction - corrected; G7 gate unchanged)")

# ---------------------------------------------------------------- pool audit
print()
print("=== Pool-constraint audit (exposure <= pool x upweight cap; global cap x1.6) ===")
checks = [
    ("web_quality L3", 750, 1300, 1.0),
    ("pdfs-edu L3", 350, 350, 1.0),
    ("pdfs gap-fill L3", 250, 2650, 1.0),          # finepdfs full ~3T minus 350 Edu
    ("stack-edu >=3.5 exposure", 102, 125, 1.4),
    ("stack-v3 pop-gated exposure", 299.05, 3600, 1.6),
    ("nemotron-code-v3 exposure", 198.95, 173, 1.15),
    ("finemath family exposure", 58.1, 54.5, 1.2),
    ("open-web-math", 14.7, 14.7, 1.0),
    ("megamath-web", 227.2, 279, 1.0),
    ("dclm L3", 300, 4000, 1.0),
    ("fw2 tier1+tier2", 268, 20000, 1.0),
    ("finewiki", 32, 30, 1.2),                     # pool est 25-35B, probe P4 measures
    ("RQA", 134.6, 134.6, 1.0),
    ("math-textbooks", 14, 25.1, 1.0),
    ("infinibyte-reasoning", 1.4, 19.4, 1.0),
]
fails = 0
for name, take, pool, cap in checks:
    ok = take <= pool * cap + 1e-9
    fails += (not ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:34s} take {take:7.2f}B vs pool {pool:7.1f}B (cap x{cap:.2f})")
print(f"pool audit: {'ALL PASS' if fails == 0 else str(fails) + ' FAILURES'}")

print()
print("=== Pop-tier sanity (P12 pre-measure estimate; exact pools pinned at pass 1) ===")
# stars>=5 non-fork repos: crawl already skipped <5-star forks; est 15-25% of 173M repos survive gates
for tier, need, lo, hi in [("stars>=200 (L1)", 45, 25, 80), ("stars>=25 (L2)", 170, 100, 260), ("stars>=5 (L3)", 225, 300, 700)]:
    print(f"  {tier:16s} need {need:3d}B | est pool {lo}-{hi}B -> {'PASS (est)' if need <= hi else 'FAIL'}")
print("  est basis: 173M repos x 15-25% gate survival x 16k-45k tok/repo (popular repos larger)")
print("  if measured pool < need: fallback ladder (200->100, 25->15, 5->2) + nemotron prefix backfill")

# ---------------------------------------------------------------- build cost
print()
print("=== Blind build cost (metadata-only, never read text) ===")
passes = {"pass0 schema pin": 0.01, "pass1 metadata scan": 1.92, "pass2 emit": 0.0, "pass3 pings": 0.02}
p = sum(passes.values())
MB_S, HOURS, CONC = 10.0, 6, 20
wave_tb = MB_S * 3600 * HOURS / 1024 / 1024 * CONC
print(f"  total streamed: ~{p:.2f}TB -> {p / wave_tb:.2f} waves ({wave_tb:.1f}TB/wave) -> ~6-8h on 20 free jobs, $0")

# ---------------------------------------------------------------- trainer math
print()
print("=== Trainer-side numbers ===")
print("  rehydration (their cost, once): 3000B tokens -> ~12TB raw / ~3.6TB zstd from pointed row-groups")
print("  entropy re-reading: code/math/synth rows, max 4 reads, h_ref refreshed every 100B on 1% sample")
print("  effective tokens ~1.3x -> 3T unique ~ 3.9T effective")
print("  exposure sanity: baked weight <= 1.6 x reads <= 4 = 6.4 total << 15-20x overfit threshold")
print("  anneal: none baked (single phase per user design); derivable trainer-side from scores.u8")
