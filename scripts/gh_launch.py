#!/usr/bin/env python3
"""PointerMix one-click GitHub launcher.

Drop in two tokens and this does the rest:

    export GITHUB_TOKEN=github_pat_...        # classic 'repo' scope or fine-grained equivalent
    export HF_TOKEN=hf_...                    # write access to the target dataset repo
    python3 scripts/gh_launch.py

What it does (never prints either token, never writes one to a tracked file):
  1. Verifies GITHUB_TOKEN, gets your GitHub login.
  2. Creates public repo <login>/pointermix (skips if it exists).
  3. Writes HF_TOKEN into the repo's Actions secrets (libsodium sealed box).
  4. Stages the release package into a scratch dir OUTSIDE the package, substitutes
     the real HF dataset repo id into the card, activates the workflows into
     .github/workflows/, commits and pushes via an Authorization header (the token
     never lands in .git/config or any file).
  5. Triggers the one-click build workflow (pointermix.yml) via workflow_dispatch.

The target dataset repo's namespace is re-resolved from HF_TOKEN by the build's
gatecheck job, so the dataset always lands under the token owner's HF account.

All registry sources are public and ODC-BY/CC-BY — since the 2026-12-27 license
decision there are NO license gates and NO manual acceptance steps left.

Env vars: GITHUB_TOKEN (required), HF_TOKEN (required), POINTERMIX_HF_REPO
(optional hint, default <github-login>/PointerMix), POINTERMIX_GH_REPO (optional,
default pointermix), POINTERMIX_PKG (optional, default the package that contains
this script).
"""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
import tempfile
import time

import requests
from nacl import encoding, public

GH_API = "https://api.github.com"
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.environ.get("POINTERMIX_PKG") or os.path.dirname(HERE)  # package root = parent of scripts/
STAGING = os.environ.get("POINTERMIX_STAGING") or tempfile.mkdtemp(prefix="pointermix-staging-")


def fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    sys.exit(1)


def gh(method: str, path: str, token: str, **kw) -> requests.Response:
    r = requests.request(method, f"{GH_API}{path}",
                         headers={"Authorization": f"Bearer {token}",
                                  "Accept": "application/vnd.github+json"}, **kw)
    return r


def _resolve_hf_namespace(hf_tok: str, hint: str) -> str:
    """Resolve the dataset repo id against the token's own HF namespace.

    The build's gatecheck job re-resolves this authoritatively; this substitution
    just makes the card cite the correct repo id from the start. Falls back to the
    hint when the Hub API is unreachable (e.g. IP-throttled sandboxes).
    """
    basename = (hint.strip().split("/")[-1] or "PointerMix") or "PointerMix"
    try:
        r = requests.get("https://huggingface.co/api/whoami-v2",
                         headers={"Authorization": f"Bearer {hf_tok}"}, timeout=15)
        if r.status_code == 200:
            user = r.json().get("name")
            if user:
                resolved = f"{user}/{basename}"
                if resolved != hint:
                    print(f"HF namespace: hint {hint!r} -> token owner {resolved!r}")
                return resolved
        print(f"HF namespace: whoami HTTP {r.status_code} - keeping hint {hint!r} "
              f"(gatecheck re-resolves authoritatively)")
    except Exception as e:  # noqa: BLE001
        print(f"HF namespace: whoami unavailable ({type(e).__name__}) - keeping hint {hint!r}")
    return hint


def main() -> int:
    gh_tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    hf_tok = os.environ.get("HF_TOKEN") or ""
    if not gh_tok:
        fail("no GITHUB_TOKEN: export it (or GH_TOKEN)")
    if not hf_tok:
        fail("no HF_TOKEN: export it (it is sealed into Actions secrets, never stored)")

    r = gh("GET", "/user", gh_tok)
    if r.status_code != 200:
        fail(f"github token invalid (HTTP {r.status_code})")
    login = r.json()["login"]
    print(f"github identity: {login}")

    gh_repo = os.environ.get("POINTERMIX_GH_REPO", "pointermix")
    hf_repo_hint = os.environ.get("POINTERMIX_HF_REPO", f"{login}/PointerMix")
    hf_repo_hint = _resolve_hf_namespace(hf_tok, hf_repo_hint)

    # 1. create repo (or refresh description + topics on the existing one)
    DESC = ("PointerMix v4.4 - a 3T-token pretraining mixture shipped as a ~2.5GB MIT-licensed "
            "pointer index (6 slices, L1/L2/L3 nested levels, ODC-BY/CC-BY sources)")
    TOPICS = ["pretraining", "datasets", "llm", "fineweb", "the-stack", "dclm", "finemath",
              "megamath", "data-mixture", "pointer-index", "mit-license"]
    r = gh("GET", f"/repos/{login}/{gh_repo}", gh_tok)
    if r.status_code == 404:
        r = gh("POST", "/user/repos", gh_tok,
               json={"name": gh_repo, "description": DESC,
                     "private": False, "has_issues": True, "has_wiki": False})
        if r.status_code not in (201, 202):
            fail(f"repo create failed (HTTP {r.status_code}): {r.text[:200]}")
        print(f"created repo {login}/{gh_repo}")
    else:
        print(f"repo {login}/{gh_repo} already exists - refreshing description + topics")
        gh("PATCH", f"/repos/{login}/{gh_repo}", gh_tok,
           json={"description": DESC,
                 "homepage": f"https://huggingface.co/datasets/{hf_repo_hint}"})
        gh("PUT", f"/repos/{login}/{gh_repo}/topics", gh_tok, json={"names": TOPICS})

    # 2. HF_TOKEN -> Actions secret (libsodium sealed box)
    pk_resp = gh("GET", f"/repos/{login}/{gh_repo}/actions/secrets/public-key", gh_tok)
    if pk_resp.status_code != 200:
        fail(f"cannot fetch actions public key (HTTP {pk_resp.status_code}) - "
             "check the token has repo secrets write scope")
    pk = pk_resp.json()
    key = public.PublicKey(pk["key"].encode("utf-8"), encoding.Base64Encoder())
    sealed = public.SealedBox(key).encrypt(hf_tok.encode("utf-8"))
    put = gh("PUT", f"/repos/{login}/{gh_repo}/actions/secrets/HF_TOKEN", gh_tok,
             json={"encrypted_value": base64.b64encode(sealed).decode(),
                   "key_id": pk["key_id"]})
    if put.status_code not in (201, 204):
        fail(f"secret write failed (HTTP {put.status_code})")
    print("Actions secret HF_TOKEN set (encrypted, never stored in plaintext)")

    # 3. stage + push (scratch dir outside the package; token only in an http header)
    if os.path.exists(STAGING):
        shutil.rmtree(STAGING)
    shutil.copytree(PKG, STAGING)
    # guard: no secret file or git state can ever enter the tree
    for dangling in (".secrets", ".git"):
        p = os.path.join(STAGING, dangling)
        if os.path.exists(p):
            shutil.rmtree(p)
    # substitute the real dataset repo id in the card (names must be right)
    readme = os.path.join(STAGING, "README.md")
    with open(readme) as f:
        txt = f.read()
    txt = txt.replace("https://huggingface.co/datasets/your-org/pointermix",
                      f"https://huggingface.co/datasets/{hf_repo_hint}")
    txt = txt.replace('pm = PointerMix("your-org/pointermix")',
                      f'pm = PointerMix("{hf_repo_hint}")')
    with open(readme, "w") as f:
        f.write(txt)
    # activate the workflows: GitHub only triggers .github/workflows/
    wf_src = os.path.join(STAGING, "build", "workflows")
    wf_dst = os.path.join(STAGING, ".github", "workflows")
    os.makedirs(wf_dst, exist_ok=True)
    n_wf = 0
    for f in sorted(os.listdir(wf_src)):
        if f.endswith(".yml"):
            shutil.copy2(os.path.join(wf_src, f), os.path.join(wf_dst, f))
            n_wf += 1
    print(f"activated {n_wf} workflows into .github/workflows/")
    # git-over-HTTPS needs BASIC auth (same scheme as actions/checkout); the token
    # exists only in this one command's argv, never in .git/config or any tracked file
    b64 = base64.b64encode(f"x-access-token:{gh_tok}".encode()).decode()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    push_args = lambda extra: ["git", "-c", f"http.extraheader=AUTHORIZATION: basic {b64}"] + extra
    for cmd in (["git", "init", "-b", "main"],
                ["git", "add", "-A"],
                ["git", "commit", "-m", "PointerMix v4.4 release: MIT-licensed index + pipeline, license-clean math ladder, verified card"],
                ["git", "remote", "add", "origin", f"https://github.com/{login}/{gh_repo}.git"],
                push_args(["push", "--force", "-u", "origin", "main"])):
        p = subprocess.run(cmd, cwd=STAGING, capture_output=True, text=True, env=env)
        if p.returncode != 0 and "already exists" not in p.stderr:
            fail(f"git step failed ({cmd[1] if len(cmd) > 1 else cmd[0]}): {p.stderr[-300:]}")
    print(f"pushed package to github.com/{login}/{gh_repo} (main)")

    # 4. trigger the one-click build (skip with POINTERMIX_NO_DISPATCH=1)
    if os.environ.get("POINTERMIX_NO_DISPATCH", "").lower() in ("1", "true", "yes"):
        print("POINTERMIX_NO_DISPATCH set - push only, build NOT dispatched "
              "(a build is already running; card-only republish can be dispatched later)")
        return 0
    time.sleep(3)
    card_only = {"card_only": True} if os.environ.get("POINTERMIX_CARD_ONLY", "").lower() in ("1", "true", "yes") else {}
    disp = gh("POST", f"/repos/{login}/{gh_repo}/actions/workflows/pointermix.yml/dispatches",
              gh_tok, json={"ref": "main",
                            "inputs": {"repo": hf_repo_hint, "tag": "v4.4", **card_only}})
    if disp.status_code == 204:
        mode = "card-only republish" if card_only else "one-click build"
        print(f"{mode} dispatched: github.com/{login}/{gh_repo}/actions")
    else:
        print(f"workflow dispatch returned HTTP {disp.status_code} "
              f"(first push may need a moment; run the workflow manually from the Actions tab)")

    print(f"\nNEXT: nothing manual - the build runs unattended (card live in ~minutes, "
          f"pointer bundle to {hf_repo_hint} in ~6-8h). All sources are public/ODC-BY; "
          f"there are no license gates left to accept.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
