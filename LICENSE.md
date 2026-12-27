# PointerMix — Data Licensing Summary (v4.4)

PointerMix is a **pointer index**: it ships metadata (row indices, weights,
scores) and instructs your loader to read the upstream sources directly, under
their own licenses. Nothing here re-distributes upstream text — but the source
selection itself is restricted to licenses that permit open redistribution, so
that any derived dataset built with PointerMix can be shared at the same level
as The Stack or FineWeb.

| Slice | Upstream dataset(s) | License |
|---|---|---|
| web_quality | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-BY 1.0 (+ Common Crawl ToU) |
| pdfs | [HuggingFaceFW/finepdfs-edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) + [HuggingFaceFW/finepdfs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) | ODC-BY 1.0 (+ Common Crawl ToU) |
| code | [HuggingFaceTB/stack-edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu), [HuggingFaceCode/stack-v3-train](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train), [nvidia/Nemotron-Pretraining-Code-v3](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Code-v3) | ODC-BY 1.0 (per-file/per-repo attribution via ScanCode; permissive allowlist enforced by policy) + CC-BY-4.0 |
| web_diversity | [mlfoundations/dclm-baseline-1.0](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0), [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), [HuggingFaceFW/finewiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki) | CC-BY-4.0 / ODC-BY 1.0 / ODC-BY 1.0 |
| math | [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath) (incl. InfiWebMath configs), [open-web-math/open-web-math](https://huggingface.co/datasets/open-web-math/open-web-math), [IFM/MegaMath](https://huggingface.co/datasets/IFM/MegaMath) (`megamath-web/`) | **ODC-BY 1.0 — all three, card-verified 2026-12-27** |
| synth_reasoning | [nvidia/Nemotron-Pretraining-Specialized-v1](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1) (selected subsets) | CC-BY-4.0 |
| annotations | [openeurollm/propella-annotations](https://huggingface.co/datasets/openeurollm/propella-annotations) | CC-BY-4.0 |

PointerMix itself (registry, bitmaps, scripts, loader) **and the entire build pipeline** are
**MIT-licensed**. This MIT license covers the PointerMix package itself — the entire
pointer index (registry.json, shard manifests, roaring keep-bitmaps, u8 weights
and scores, the reference loader) and the entire build pipeline (filter
policies, probes, scanners, emitters, gate validators, GitHub Actions
workflows). The index is metadata only: it ships no document text and is not a
derivative of any source's text. Rehydrated documents are read directly from
the upstream repositories under their own licenses — ODC-BY 1.0 or CC-BY-4.0
for every selected source (see the table above for the per-slice details and
attribution requirements). Redistributing, remixing, or re-hosting the
PointerMix index itself is unrestricted under MIT.

## Excluded on license grounds

- `nvidia/Nemotron-CC-Math-v1` — NVIDIA Data Agreement for Model Training;
  restricts redistribution below The-Stack level; gated; Phi-4-inheritance
  clause. **Removed from the math slice on 2026-12-27.**
- `nvidia/Nemotron-Math-v2` — NVIDIA license; same redistribution concern.
  **Removed on 2026-12-27.**
- `TIGER-Lab/MathPile` — non-commercial terms.
- `EleutherAI/proof-pile-2` — mixed licenses (incl. arXiv), not uniformly
  redistributable.
- MegaMath's synthetic portion (`megamath-synth`, ~80B) — not selected; the
  synthetic slice uses the CC-BY-4.0 Nemotron-Pretraining subsets instead.

## Attribution

ODC-BY sources require attribution to their upstream providers (listed above,
with Common Crawl ToU where applicable). CC-BY-4.0 sources require attribution
and carry the license forward. The pointer bundle ships per-source license tags
so downstream rehydration can attach them automatically.

## Opt-out

If you are a website owner whose content appears in one of the indexed sources
and you wish to be excluded, contact the upstream dataset maintainers (the
FineWeb/FinePDFs family publishes opt-out mechanisms) — or open an issue on the
PointerMix build repo and the affected shards will be dropped from the keep-set
in the next build.
