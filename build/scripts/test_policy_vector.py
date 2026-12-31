"""Differential test: vectorized policy paths vs the per-row reference.

Two guarantees, both required before any real emit:
  1. For every policy that implements apply_batch (web_quality, web_diversity, pdfs),
     apply_batch(enrich_batch(tbl)) is element-for-element identical to
     apply(_enrich(row)) over random rows carrying None/boundary values on every branch
     (tiers, thresholds, list-typed fw_edu_scores, the deterministic tier-3 hash).
  2. emit._process_chunk's batch streaming (batches split at shard boundaries, tiny
     batch sizes to force several splits per shard) reproduces the brute-force per-shard
     keep/scores/weights for BOTH a vectorized and a per-row policy, and the per-shard
     keep container round-trips through emit.read_keep_container.

Run:  python build/scripts/test_policy_vector.py   -> must print ALL PASS  (CI preflight)
"""

import json
import os
import pathlib
import random
import shutil
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PKG = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / "build" / "src"))
sys.path.insert(0, str(PKG / "build"))              # policy.* import root
sys.path.insert(0, str(PKG))                        # registry.json / loader.py

import emit  # noqa: E402
import loader  # noqa: E402
import policy.code  # noqa: E402
import policy.web_diversity  # noqa: E402  # noqa: F811 (CONSTANT_KINDS checks below)
import policy.math  # noqa: E402
import policy.pdfs  # noqa: E402
import policy.web_diversity  # noqa: E402
import policy.web_quality  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


def ref_rows(pol, source, slice_id, tbl, shard_path, global_start):
    """Per-row reference path exactly as emit._process_chunk's fallback runs it."""
    keep, sc, w = [], [], []
    for i, row in enumerate(tbl.to_pylist()):
        emit._enrich(row, source, slice_id, shard_path, global_start + i)
        k, s_, w_ = pol.apply(row, pol.CFG)
        keep.append(bool(k)); sc.append(int(s_) if s_ is not None else 0); w.append(int(w_) if w_ is not None else 10)
    clip = lambda a: np.clip(np.asarray(a, np.int64), 0, 255).astype(np.uint8)   # emit's u8 contract
    return np.array(keep, bool), clip(sc), clip(w)


def vec_rows(pol, source, slice_id, tbl, shard_path, global_start):
    t = emit.enrich_batch(emit._null_fill(tbl, pol), source, slice_id, shard_path, global_start)
    k, s_, w_ = pol.apply_batch(t, pol.CFG)
    return np.asarray(k, bool), np.asarray(s_, np.uint8), np.asarray(w_, np.uint8)


def compare(label, pol, source, slice_id, tbl, shard_path="data/xxx/train/001_00000.parquet"):
    for gs in (0, 123_457):
        rk, rs, rw = ref_rows(pol, source, slice_id, tbl, shard_path, gs)
        vk, vs, vw = vec_rows(pol, source, slice_id, tbl, shard_path, gs)
        # only KEPT rows ship scores/weights (emit contract) -> compare on the keep-set
        ok_keep = np.array_equal(rk, vk)
        ok_sc = ok_keep and np.array_equal(rs[rk], vs[vk])
        ok_w = ok_keep and np.array_equal(rw[rk], vw[vk])
        detail = ""
        if not ok_keep:
            bad = np.where(rk != vk)[0][:5]
            detail = f"keep diffs at {bad.tolist()} ref={rk[bad].tolist()} vec={vk[bad].tolist()}"
        elif not ok_sc:
            bad = np.where(rs[rk] != vs[vk])[0][:5]
            detail = f"score diffs at kept-pos {bad.tolist()} ref={rs[rk][bad].tolist()} vec={vs[vk][bad].tolist()}"
        elif not ok_w:
            bad = np.where(rw[rk] != vw[vk])[0][:5]
            detail = f"weight diffs at kept-pos {bad.tolist()} ref={rw[rk][bad].tolist()} vec={vw[vk][bad].tolist()}"
        check(f"{label} gstart={gs} n={tbl.num_rows} kept={int(rk.sum())}", ok_keep and ok_sc and ok_w, detail)


TYPES = {"int_score": pa.int64(), "token_count": pa.int64(), "language_score": pa.float64(),
         "url": pa.string(), "language": pa.string(), "minhash_cluster_size": pa.int64(),
         "fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob": pa.float64(),
         "propella_quality": pa.string(), "propella_edu": pa.string(),
         "fw_edu_scores": pa.list_(pa.float64()), "score": pa.float64(), "config": pa.string()}


def typed(d: dict) -> pa.Table:
    """pa.table with explicit column types (all-None columns must not infer `null`)."""
    return pa.table({k: (v if isinstance(v, pa.Array) else pa.array(v, type=TYPES[k])) for k, v in d.items()})


def pick(rng, seq):
    return seq[rng.randrange(len(seq))]


def main():
    rng = random.Random(20261230)
    N = 60_000
    LT = emit._lang_table()
    tier1 = [k for k, v in LT.items() if v.get("tier") == 1][:3] or ["eng_Latn"]
    tier2 = [k for k, v in LT.items() if v.get("tier") != 1][:3]

    # ---------------------------------------------------------------- web_quality
    pol = policy.web_quality
    tbl = typed({
        "int_score": [pick(rng, [None, 0, 1, 2, 3, 4, 5, 6, 100, -1]) for _ in range(N)],
        "token_count": [pick(rng, [None, 0, -5, 249, 250, 251, 24_999, 25_000, 25_001, 10**6]) for _ in range(N)],
        "language_score": [pick(rng, [None, 0.0, 0.59, 0.6, 0.61, 1.0, -1.0]) for _ in range(N)],
        "url": [f"https://x/{i}" for i in range(N)],
    })
    compare("web_quality apply_batch==apply", pol, "HuggingFaceFW/fineweb-edu", "web_quality", tbl)

    # ------------------------------------------------------------ web_diversity
    pol = policy.web_diversity
    dclm = typed({
        "fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob":
            [pick(rng, [None, 0.0049, 0.01, 0.0169, 0.017, 0.018, 0.5, 0.949, 0.95, 0.99, 1e-9]) for _ in range(N)],
        "url": [f"https://d/{i}" for i in range(N)], "language": [None] * N,
        "language_score": [None] * N, "minhash_cluster_size": [None] * N,
    })
    compare("web_diversity/dclm apply_batch==apply", pol, "mlfoundations/dclm-baseline-1.0", "web_diversity", dclm)

    fw2 = typed({
        "language": [pick(rng, [None, "zzz_Zzzz_unknown", *tier1, *tier2, ""]) for _ in range(N)],
        "language_score": [pick(rng, [None, 0.0, 0.29, 0.3, 0.755, 0.683, 0.9, 1.0, -0.1]) for _ in range(N)],
        "minhash_cluster_size": [pick(rng, [None, 0, -1, 1, 2, 3, 4, 5, 6, 99, 100, 101, 999, 1000, 1001, 10**6]) for _ in range(N)],
        "url": [f"https://w/{i}" for i in range(N)],
    })
    compare("web_diversity/fineweb-2 apply_batch==apply", pol, "HuggingFaceFW/fineweb-2", "web_diversity", fw2)
    wiki = typed({
        "propella_quality": [pick(rng, [None, "", "good", "bad", "excellent", "fair", "narrative"]) for _ in range(N)],
        "propella_edu": [pick(rng, [None, "", "moderate", "low", "high"]) for _ in range(N)],
        "language": ["eng_Latn"] * N, "language_score": [0.99] * N,
        "minhash_cluster_size": [1] * N, "url": [None] * N,
    })
    compare("web_diversity/finewiki apply_batch==apply", pol, "HuggingFaceFW/finewiki", "web_diversity", wiki)
    fw2q = typed({
        "language": [pick(rng, [None, *tier1, *tier2]) for _ in range(N)],
        "language_score": [pick(rng, [None, 0.0, 0.3, 0.9]) for _ in range(N)],
        "minhash_cluster_size": [pick(rng, [None, 1, 2, 7, 500, 2000]) for _ in range(N)],
        "propella_quality": [pick(rng, [None, "", "good", "fair"]) for _ in range(N)],
        "propella_edu": [pick(rng, [None, "", "moderate", "low"]) for _ in range(N)],
        "url": [None] * N,
    })
    compare("web_diversity/fineweb-2 + propella apply_batch==apply", pol, "HuggingFaceFW/fineweb-2", "web_diversity", fw2q)

    # ------------------------------------------------------------------- pdfs
    pol = policy.pdfs
    pdfs = typed({
        "fw_edu_scores": pa.array([pick(rng, [None, [], [1.0], [2.49, 2.51], [3.0, 3.0], [2.5], [2.4999],
                                          [None], [None, 4.0], [1.0, 5.0, 2.0], [0.1, 0.2]]) for _ in range(N)],
                                  type=pa.list_(pa.float64())),
        "language": [pick(rng, [None, "eng_Latn", "EN", "en", "fra_Latn", "", "deu"]) for _ in range(N)],
        "token_count": [pick(rng, [None, 0, 1, 10**5]) for _ in range(N)],
        "url": [None] * N,
    })
    compare("pdfs/finepdfs apply_batch==apply", pol, "HuggingFaceFW/finepdfs", "pdfs", pdfs)
    pdfs_p = pdfs.append_column("propella_quality", pa.array(
        [pick(rng, [None, "", "good", "fair", "excellent"]) for _ in range(N)])).append_column(
        "propella_edu", pa.array([pick(rng, [None, "", "moderate", "low"]) for _ in range(N)]))
    compare("pdfs/finepdfs + propella apply_batch==apply", pol, "HuggingFaceFW/finepdfs-edu", "pdfs", pdfs_p)

    # ------------------------------------------------ code: stack-edu vectorized twin
    pol = policy.code
    se = pa.table({"score": pa.array([pick(rng, [None, 0.0, 3.4, 3.4999, 3.5, 3.51, 4.4999, 4.5, 5.0, 10.0, -1.0, 2.0])
                                     for _ in range(N)], type=pa.float64()),
                   "url": [None] * N, "language": [None] * N, "num_files": [None] * N,
                   "github_metadata": pa.array([None] * N, type=pa.struct([pa.field("stars", pa.int64())]))})
    se = se.drop_columns(["num_files", "github_metadata"])      # stack-edu shape: score only
    try:
        pol.apply_batch(emit._null_fill(se, pol), pol.CFG)
        shape_ok = True
    except NotImplementedError:
        shape_ok = False
    check("code.apply_batch accepts the stack-edu score-only shape", shape_ok)
    if shape_ok:
        compare("code/stack-edu apply_batch==apply", pol, "HuggingFaceTB/stack-edu", "code", se)

    # ------------------------------------------- code: stack-v3 repo shape (172.8M rows)
    # github_metadata struct with stars/is_fork (+ nulls, struct nulls) and num_files boundaries;
    # score column absent (null-filled by emit) -> the apply() stars ladder.
    gm_type = pa.struct([pa.field("stars", pa.int64()), pa.field("is_fork", pa.bool_()),
                         pa.field("owner", pa.string())])
    sv = pa.table({
        "github_metadata": pa.array([pick(rng, [None, {"stars": st, "is_fork": fk, "owner": "o"}])
                                    for st, fk in zip([pick(rng, [None, 0, 4, 5, 24, 25, 199, 200, 201, 1000, 10**6])
                                                      for _ in range(N)],
                                                     [pick(rng, [None, True, False]) for _ in range(N)])],
                                   type=gm_type),
        "num_files": pa.array([pick(rng, [None, 2, 3, 9999, 10000, 10001, 0, -1]) for _ in range(N)],
                              type=pa.int64()),
    })
    try:
        pol.apply_batch(emit._null_fill(sv, pol), pol.CFG)
        sv_ok = True
    except NotImplementedError:
        sv_ok = False
    check("code.apply_batch accepts the stack-v3 repo-shape", sv_ok)
    if sv_ok:
        compare("code/stack-v3 apply_batch==apply", pol, "HuggingFaceCode/stack-v3-train", "code", sv)
    # struct without the stars field (older shard schema): stars -> 0 -> every row drops, like apply()
    sv_nostars = pa.table({"github_metadata": pa.array([{"is_fork": False} for _ in range(200)],
                                                      type=pa.struct([pa.field("is_fork", pa.bool_())]))})
    try:
        k_ns, _, _ = pol.apply_batch(emit._null_fill(sv_nostars, pol), pol.CFG)
        check("code.apply_batch stack-v3 without stars drops all (== apply)", not bool(np.asarray(k_ns).any()))
    except NotImplementedError:
        check("code.apply_batch stack-v3 without stars drops all (== apply)", False, "NotImplementedError")
    mixed = sv.append_column("score", pa.array([4.0] * N, type=pa.float64()))
    try:
        pol.apply_batch(emit._null_fill(mixed, pol), pol.CFG)
        refused = False
    except NotImplementedError:
        refused = True
    check("code.apply_batch refuses mixed score+repo-shape rows (emit falls back to apply)", refused)

    # -------------------------------- CONSTANT_KINDS == per-row apply on a bare row
    for pol, source, slice_id in ((policy.math, "IFM/MegaMath", "math"), (policy.math, "open-web-math/open-web-math", "math"),
                                  (policy.web_diversity, "HuggingFaceFW/finewiki", "web_diversity"),
                                  (policy.code, "nvidia/Nemotron-Pretraining-Code-v3", "code")):
        const = getattr(pol, "CONSTANT_KINDS", {}).get(emit.SOURCE_KIND[source])
        row = emit._enrich({}, source, slice_id, "data/x/train/0.parquet", 0)
        k, sc_, w_ = pol.apply(row, pol.CFG)
        check(f"CONSTANT_KINDS for kind {emit.SOURCE_KIND[source]} == apply(bare row)",
              const == (True, int(k and sc_), int(w_)) and k is True, f"const={const} apply={(k, sc_, w_)}")

    # ------------------------------------------ chunk streaming + container round trip
    tmp = tempfile.mkdtemp(prefix="pmx_vec_")
    try:
        shards = [{"shard_path": f"data/tam_Taml/train/{i}_0000{i}.parquet", "n_rows": n,
                    "row_group_sizes": [n], "bytes": 1000 + i} for i, n in enumerate((7, 5, 11, 1, 23))]
        rows_n = sum(s["n_rows"] for s in shards)
        chunk = pa.table({
            "language": [pick(rng, [None, *tier1, *tier2, "zzz_Zzzz"]) for _ in range(rows_n)],
            "language_score": [rng.choice([None, 0.0, 0.3, 0.9]) for _ in range(rows_n)],
            "minhash_cluster_size": [pick(rng, [None, 0, 1, 2, 3, 4, 7, 500, 2000]) for _ in range(rows_n)],
            "url": [None] * rows_n,
        })
        pq.write_table(chunk, os.path.join(tmp, "all_fineweb_2_0000.parquet"), row_group_size=9)
        side = {"source": "HuggingFaceFW/fineweb-2", "shards": shards, "rows_read": rows_n}
        chunk_m = pa.table({
            "int_score": [pick(rng, [None, 0, 1, 2, 3, 4, 5]) for _ in range(rows_n)],
            "score": [pick(rng, [None, 0.5, 3.0, 4.9]) for _ in range(rows_n)],
            "config": [pick(rng, [None, "infiwebmath4plus", "finemath3", "infiwebmath3", "finemath", "x4"]) for _ in range(rows_n)],
        })
        pq.write_table(chunk_m, os.path.join(tmp, "all_finemath_0000.parquet"), row_group_size=9)

        def brute(pol, source, slice_id, table, side_, g0=0):
            rows = table.to_pylist()
            out, pos = [], 0
            for s in side_["shards"]:
                k, sc, w = [], [], []
                for local in range(s["n_rows"]):
                    r = dict(rows[pos + local])
                    emit._enrich(r, source, slice_id, s["shard_path"], g0 + pos + local)
                    kk, ss, ww = pol.apply(r, pol.CFG)
                    if kk:
                        k.append(local); sc.append(int(ss)); w.append(int(ww))
                out.append((np.array(k, np.uint32), np.clip(np.array(sc, np.int64), 0, 255).astype(np.uint8), np.clip(np.array(w, np.int64), 0, 255).astype(np.uint8)))
                pos += s["n_rows"]
            return out

        emit.VECTOR_BATCH_ROWS, emit.ROW_BATCH_ROWS = 3, 4     # force several splits per shard
        cases = ((policy.web_diversity, "HuggingFaceFW/fineweb-2", "web_diversity", "all_fineweb_2_0000.parquet",
                  side, chunk, "streamed vectorized web_diversity"),
                 (policy.math, "HuggingFaceTB/finemath", "math", "all_finemath_0000.parquet",
                  dict(side, source="HuggingFaceTB/finemath"), chunk_m, "streamed per-row math (int/score/config)"))
        for pol, source, slice_id, fname, side_, table, label in cases:
            out_dir = os.path.join(tmp, label.replace(" ", "_"))
            sink = emit.SliceSink(out_dir, slice_id)
            n = emit._process_chunk(side_, os.path.join(tmp, fname), pol, slice_id, sink, 0)
            stats = sink.finalize()
            exp = brute(pol, source, slice_id, table, side_)
            bms = emit.read_keep_container(os.path.join(out_dir, "keep.roaring"))
            got = [(np.array(bms[i].to_array(), dtype=np.uint32), None, None) for i in range(len(bms))]
            ok = n == rows_n and len(bms) == len(shards) and all(
                np.array_equal(g[0], e[0]) for g, e in zip(got, exp))
            sc_path, w_path = (os.path.join(out_dir, "scores.u8.shards"), os.path.join(out_dir, "weights.u8.shards"))
            exp_sc = np.concatenate([e[1] for e in exp]); exp_w = np.concatenate([e[2] for e in exp])
            def cat(path, magic):
                idx = loader.read_u8_index(path, magic)
                return np.concatenate([loader.read_u8_shard(path, idx, i) for i in range(len(idx))])
            if exp_sc.size and os.path.exists(sc_path):
                ok = ok and np.array_equal(cat(sc_path, b"PMXS"), exp_sc)
            if exp_w.size and os.path.exists(w_path):
                ok = ok and np.array_equal(cat(w_path, b"PMXW"), exp_w)
            ok = ok and os.path.exists(os.path.join(out_dir, "shards.parquet")) and stats["kept_rows"] == int(sum(len(e[0]) for e in exp))
            check(label + " (shard-boundary splits)", ok,
                  f"rows={n} shards={len(bms)} kept={stats['kept_rows']} scores={'y' if os.path.exists(sc_path) else 'n'} "
                  f"weights={'y' if os.path.exists(w_path) else 'n'}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("VECTOR TESTS:", "ALL PASS" if not fails else f"FAILURES: {fails}")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
