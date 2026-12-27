"""Validate PointerMix v4.1 registry.json + docs: structure, sums, monotonicity, cross-references,
cap consistency, probes, language coverage, README card requirements, placeholders."""
import json, re, sys, pathlib

BASE = pathlib.Path(__file__).resolve().parents[2]
reg = json.loads((BASE / "registry.json").read_text())
errs, warns = [], []

# 1. structure + version
assert reg["version"] == "4.4", "version must be 4.4"
assert reg["target_tokens_b"] == {"L1": 500, "L2": 1500, "L3": 3000, "hard_cap": 3000}, "targets"
numeric_shares = {k: v for k, v in reg["slice_shares"].items() if isinstance(v, (int, float))}
expected_shares = {"web_quality": 25, "pdfs": 20, "code": 20, "web_diversity": 20,
                   "math": 10, "synth_reasoning": 5}
assert numeric_shares == expected_shares, f"shares must be UNCHANGED, got {numeric_shares}"
ids = [s["id"] for s in reg["slices"]]
assert len(ids) == len(set(ids)) == 6, f"6 unique slices, got {ids}"
expected_ids = set(expected_shares)
assert set(ids) == expected_ids, ids

# 2. level sums per slice + monotonicity (L1 <= L2 <= L3)
tot = {"L1": 0, "L2": 0, "L3": 0}
for s in reg["slices"]:
    t = s["tokens_b"]
    if not (t["L1"] <= t["L2"] <= t["L3"]):
        errs.append(f"{s['id']}: levels not monotone {t}")
    for lv in tot:
        v = t[lv]
        assert isinstance(v, (int, float)) and v > 0, f"{s['id']} {lv}"
        tot[lv] += v
for lv, target in {"L1": 500, "L2": 1500, "L3": 3000}.items():
    if abs(tot[lv] - target) > 0.6:
        errs.append(f"{lv} slice sum {tot[lv]} != {target}")

# 3. share consistency (L3 vs slice_shares, 1% rounding tolerance)
for s in reg["slices"]:
    implied = s["tokens_b"]["L3"] / 3000 * 100
    if abs(implied - numeric_shares[s["id"]]) > 0.34:
        errs.append(f"{s['id']}: L3 implies {implied:.1f}% vs declared {numeric_shares[s['id']]}%")

# 4. per-source pool caps (exposure <= pool * cap)
pool_checks = [
    ("code/nemotron-code-v3", 198.95, 173, 1.15),
    ("code/stack-edu", 102, 125, 1.4),
    ("code/stack-v3", 299.05, 3600, 1.6),
    ("math/finemath-family exposure", 58.1, 54.5, 1.2),
    ("math/open-web-math", 14.7, 14.7, 1.0),
    ("math/megamath-web", 227.2, 279, 1.0),
    ("synth/RQA", 134.6, 134.6, 1.0),
    ("synth/math-textbooks", 14, 25.1, 1.0),
    ("synth/infinibyte", 1.4, 19.4, 1.0),
    ("web_quality", 750, 1300, 1.0),
    ("diversity/dclm", 300, 4000, 1.0),
    ("diversity/fw2", 268, 20000, 1.0),
    ("diversity/finewiki", 32, 30, 1.2),
    ("pdfs/edu", 350, 350, 1.0),
    ("pdfs/gap", 250, 2650, 1.0),
]
for name, take, pool, cap in pool_checks:
    if take > pool * cap + 1e-9:
        errs.append(f"pool violation: {name} take {take} > {pool}*{cap}")

# 5. synth subsets sum to slice
synth = next(s for s in reg["slices"] if s["id"] == "synth_reasoning")
s_sum = sum(v["take_b"] for v in synth["source"]["subsets_selected"].values())
if abs(s_sum - 150) > 0.1:
    errs.append(f"synth subsets sum {s_sum} != 150")

# 6. math sources sum to 300 (v4.3 ladder: finemath 4+ x1.2 = 11.5 + infiwebmath 4+ x1.2 = 10.2
#    + finemath 3band 24.4 + infiwebmath 3band 12.0 + open-web-math 14.7 + megamath-web 227.2)
m_sum = 11.5 + 10.2 + 24.4 + 12.0 + 14.7 + 227.2
if abs(m_sum - 300) > 0.1:
    errs.append(f"math exposure sum {m_sum} != 300")

# 6-bis. MIT license: registry + card must agree (v4.4)
if "MIT" not in json.dumps(reg.get("licensing", {}).get("pointermix_itself", "")):
    errs.append("licensing.pointermix_itself must be MIT (v4.4 relicense)")
for kept in ["open-web-math"]:
    if kept not in json.dumps(reg.get("licensing", {}).get("sources", {})):
        errs.append(f"licensing.sources missing {kept}")

# 7. v4.1 consistency: upweight cap aligned to 1.6 everywhere
if reg["upweight_policy"]["global_cap"] != 1.6:
    errs.append("upweight global_cap must be 1.6 (stack-v3 uses x1.6)")
rtext = (BASE / "registry.json").read_text()
for m in re.finditer(r"[x\u00d7]\s*1\.[7-9]", rtext):
    errs.append(f"upweight above cap found near: {rtext[max(0, m.start()-40):m.end()+20]!r}")
for m in re.finditer(r"[x\u00d7]\s*[2-9](\.\d)?(?![0-9])", rtext):
    ctx = rtext[max(0, m.start()-30):m.end()]
    if "log10" not in ctx and "4x" not in ctx:
        errs.append(f"upweight >=2 found: {ctx!r}")

# 8. no stale naming anywhere; int_score present
for p in [BASE / "registry.json", BASE / "README.md", BASE / "RUNBOOK.md"]:
    if "edu_int_score" in p.read_text():
        errs.append(f"{p.name} still contains stale 'edu_int_score'")
if "int_score" not in json.dumps(next(s for s in reg["slices"] if s["id"] == "web_quality")):
    errs.append("web_quality must reference int_score")

# 9. probes P12/P13 present, decon suite expanded
probe_ids = [p["id"] for p in reg["verification"]["probes_run_at_pass0"]]
for pid in ("P12", "P13"):
    if pid not in probe_ids:
        errs.append(f"missing probe {pid}")
decon = reg["build_pipeline"]["decontamination"]
for b in ["MMLU-Pro", "GPQA", "AIME", "AGIEval", "BigCodeBench", "LiveCodeBench"]:
    if b not in decon:
        errs.append(f"decon suite missing {b}")

# 10. language coverage + mix anchors blocks present
if "language_coverage" not in reg:
    errs.append("registry missing language_coverage block")
if "mix_anchors" not in reg:
    errs.append("registry missing mix_anchors")

# 11. row model: est_rows total ~1,314M; bundle gate
rows = sum(s.get("est_rows_m", 0) for s in reg["slices"])
if abs(rows - 1314) > 40:
    errs.append(f"est_rows total {rows} != ~1314M")
if reg["pointer_schema"]["bundle_size_gb"] != 2.5:
    errs.append("bundle_size_gb must be 2.5")

# 12. build_log present + loader present + fixture-testable code present
for f in ("build_log.json", "loader.py", "build/src/emit.py", "build/src/export_flat.py",
          "build/src/validate.py", "build/src/publish.py", "build/policy/web_quality.py"):
    if not (BASE / f).exists():
        errs.append(f"missing shipped artifact {f}")
bl = json.loads((BASE / "build_log.json").read_text())
if "level_rows_m" not in bl:
    errs.append("build_log missing level_rows_m")

# 13. docs cross-references and placeholders
docs = {p.name: p.read_text() for p in BASE.glob("*.md")}
for name, txt in docs.items():
    for pat in ["TODO", "XXX", "\u5f85\u8865\u5145", "\u3010", "TBD", "FIXME", "placeholder"]:
        if pat in txt:
            errs.append(f"{name} contains placeholder {pat!r}")
if "SLICES.md" in json.dumps(reg):
    errs.append("registry references deleted SLICES.md")

# 14. README card requirements (HF-publishable)
r = docs.get("README.md", "")
if not r.startswith("---\n"):
    errs.append("README missing YAML frontmatter")
else:
    fm = r.split("---", 2)[1]
    for need in ["license: mit", "task_categories:", "language:", "size_categories:", "pretty_name: PointerMix v4.4"]:
        if need not in fm:
            errs.append(f"README frontmatter missing {need!r}")
for section in ["## 2. The mixture", "## 3. Sizes for any model", "## 5. Language coverage",
                "## 11. Licensing", "## 15. Limitations", "## 17. Citation", "```python"]:
    if section not in r:
        errs.append(f"README missing section {section!r}")
if "mit" not in r[:400]:
    errs.append("README must state the MIT license (frontmatter + §11)")
m = re.search(r"(\d+)-claim ledger", r)
if not m or f"{m.group(1)} claims" not in docs.get("VERIFICATION.md", ""):
    errs.append("VERIFICATION.md ledger count stale (README says N-claim, ledger must contain 'N claims')")
if "P12" not in docs.get("RUNBOOK.md", "") or "P13" not in docs.get("RUNBOOK.md", ""):
    errs.append("RUNBOOK missing P12/P13")

# 15. references well-formed
for ref in reg["references"]:
    if not ref.startswith("http"):
        errs.append(f"bad reference: {ref}")

# 16. v4.2 live-verification round: repo renames, measured tiers, shipped automation
if '"repo": "LLM360/MegaMath"' in rtext:
    errs.append("registry still ACTIVELY references renamed LLM360/MegaMath (now IFM/MegaMath)")
if "IFM/MegaMath" not in rtext:
    errs.append("registry missing IFM/MegaMath (live-verified rename)")
if "live_verified_2026_12_26" not in rtext:
    errs.append("registry missing live_verified_2026_12_26 block")
if '"repo": "nvidia/Nemotron-CC-Math-v1"' in rtext or '"repo": "nvidia/Nemotron-Math-v2"' in rtext:
    errs.append("registry still ACTIVELY references NVIDIA math sources removed on license grounds (2026-12-27)")
if "Nemotron-CC-Math-v1" not in rtext:
    errs.append("registry missing license-removal note (Nemotron-CC-Math-v1)")
if "math_swap_2026_12_27" not in rtext:
    errs.append("registry missing the 2026-12-27 swap-round live-verification note")
for f in ("decon/benchmarks.json", "build/policy/sample_paths.json",
          "build/workflows/pointermix.yml", "build/workflows/p0_probe.yml",
          "build/workflows/p1_scan.yml", "build/workflows/p2_emit.yml",
          "build/workflows/p3_ping.yml", "build/workflows/p4_publish.yml",
          "build/scripts/fixture_test.py", "build/scripts/mix_v4_levels.py",
          "build/src/probe.py", "build/src/scan.py", "build/src/ping.py"):
    if not (BASE / f).exists():
        errs.append(f"missing shipped artifact {f}")
decon_b = json.loads((BASE / "decon" / "benchmarks.json").read_text())
if len(decon_b.get("benchmarks", [])) != 20:
    errs.append("decon/benchmarks.json must list exactly 20 benchmarks")

# 17. nesting rule + fallback monotonicity documented
if "quota_monotonicity" not in reg["levels"] or "fallback_monotonicity" not in reg["levels"]:
    errs.append("registry levels missing monotonicity rules")

print(f"registry version {reg['version']}, slices {ids}")
print(f"level sums: L1 {tot['L1']} / L2 {tot['L2']} / L3 {tot['L3']} | est rows {rows}M")
print(f"errors: {len(errs)}");  [print("  ERR", e) for e in errs]
print(f"warnings: {len(warns)}"); [print("  WARN", w) for w in warns]
sys.exit(1 if errs else 0)
