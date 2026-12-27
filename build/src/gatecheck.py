"""Build-time authenticated identity + source-reachability check — runs as the FIRST job of the
one-click build (card-publish), before pass 0 spends any hours.

Closes ledger claim 61 (authenticated live-verification round) on every build, and
enforces the fail-loud prerequisite before ~6-8h of compute is spent:

  1. HF_TOKEN must be valid (whoami) — a broken token aborts in minute 3, not hour 6.
  2. EVERY registry source must be publicly reachable and UNGATED. Since the
     2026-12-27 license decision, the build ships zero gated sources (the all-ODC-BY
     math ladder) — a gated=True reply means the registry drifted and must be fixed.

Also resolves the target dataset repo namespace from the token itself, so the
dataset always lands in the token owner's namespace even if the GitHub login and
the HF username differ.

Outputs (key=value lines, consumable via $GITHUB_OUTPUT):
  repo=<hf-user>/<basename>   final dataset repo id
  hf_user=<username>          token identity
  gate=public                 all sources reachable, none gated

NEVER prints the token. Report: gatecheck_report.json (no secrets inside).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from huggingface_hub import HfApi
from huggingface_hub.utils import (GatedRepoError, HfHubHTTPError,
                                   RepositoryNotFoundError)

SOURCES = [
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
    "openeurollm/propella-annotations",
]


def out(k: str, v: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    line = f"{k}={v}"
    print(line)
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


def whoami_retry(api: HfApi, tries: int = 10):
    last = None
    for i in range(tries):
        try:
            return api.whoami()
        except HfHubHTTPError as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            last = f"{type(e).__name__} HTTP {status}"
            if status == 401 or status == 403:
                raise
            wait = 10 + 6 * i  # 10,16,22,... cap ~64s per wait
            print(f"hub 429/throttle ({last}) - backoff {wait}s (attempt {i+1}/{tries})")
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001
            last = type(e).__name__
            time.sleep(10)
    raise RuntimeError(f"whoami failed after {tries} attempts ({last})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", default="", help="hint repo id (namespace may be replaced)")
    a = ap.parse_args()

    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        print("FAIL: HF_TOKEN is empty - set the Actions secret (repo Settings -> "
              "Secrets and variables -> Actions).")
        return 1

    api = HfApi(token=tok)
    try:
        who = whoami_retry(api)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: HF_TOKEN rejected by the Hub ({type(e).__name__}). Verify the token "
              "is a fine-grained token with write access to the target dataset repo, "
              "then update the Actions secret and re-run this workflow.")
        return 1

    auth = who.get("auth", {}) or {}
    role = (auth.get("accessToken", {}) or {}).get("role", "?")
    user = who.get("name", "?")
    print(f"IDENTITY: user={user} token_role={role} (token itself never printed)")

    # namespace resolution: the dataset repo ALWAYS lands in the token owner's namespace
    basename = (a.want.strip().split("/")[-1] if a.want.strip() else "PointerMix") or "PointerMix"
    repo = f"{user}/{basename}"
    if a.want.strip() and a.want.strip() != repo:
        print(f"NAMESPACE: hint {a.want!r} != token owner {user!r} -> using {repo!r}")
    out("hf_user", user)
    out("repo", repo)

    # authenticated live-verification round over all sources (claim 61)
    rows = []
    for r in SOURCES:
        entry = {"repo": r}
        for attempt in range(4):
            try:
                info = api.dataset_info(r, token=tok)
                entry.update(status="ok", gated=bool(getattr(info, "gated", False)),
                             sha=(getattr(info, "sha", "") or "")[:12])
                break
            except GatedRepoError:
                entry.update(status="gated-not-accepted", gated=True)
                break
            except RepositoryNotFoundError:
                entry.update(status="MISSING")
                break
            except HfHubHTTPError as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status == 429 and attempt < 3:
                    time.sleep(15 * (attempt + 1))
                    continue
                entry.update(status=f"error:HTTP{status}")
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    entry.update(status=f"error:{type(e).__name__}")
                else:
                    time.sleep(10)
        rows.append(entry)
        print(f"  {entry['status']:<26} gated={str(entry.get('gated', '-')):<5} {r}")

    n_ok = sum(1 for r in rows if r["status"] == "ok")
    n_gated = sum(1 for r in rows if r.get("gated"))
    gate_state = "public" if n_ok == len(SOURCES) and n_gated == 0 else "check"
    with open("gatecheck_report.json", "w") as f:
        json.dump({"round": "build-time authenticated verify", "user": user,
                   "gate": gate_state, "sources": rows}, f, indent=2)

    if n_ok < len(SOURCES):
        print(f"\nFAIL: {len(SOURCES) - n_ok} of {len(SOURCES)} sources not reachable with this "
              "token (MISSING / gated / HTTP errors above). The registry must match reality "
              "before ~6-8h of compute is spent - fix the registry or the token and re-run.")
        out("gate", gate_state)
        return 1
    if n_gated:
        print(f"\nFAIL: {n_gated} source(s) report gated=True. Since the 2026-12-27 license "
              "decision the build ships zero gated sources (all-ODC-BY math ladder) - a gated "
              "reply means the registry drifted. Remove the source or replace it, then re-run.")
        out("gate", gate_state)
        return 1

    print(f"\nGATE OK: all {len(SOURCES)} sources public and reachable - zero license gates "
          "remain (2026-12-27 license-clean ladder)")
    out("gate", "public")
    print(f"SUMMARY: {n_ok}/{len(SOURCES)} sources reachable with this token | report: gatecheck_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
