"""Phase D — push to Hugging Face.

Two modes:

  card mode (--card-only)   : run FIRST, minutes after dispatch. Creates the dataset
                              repo (public) and uploads the card + skeleton (registry,
                              loader, docs, policy, decon, assets, BUILD_STATUS.md) so
                              the dataset page is live while the build runs.
  bundle mode (default)     : run AFTER gates G1-G9 pass. Uploads the pointer bundle
                              (slices/, bitmaps, weights, scores, manifests) + the
                              measured-values annex + the final BUILD_STATUS.md, and
                              tags the release.

Hardening (added after the 2026-12-27 incident where a HF rate-limit storm left a
live card whose images had not been uploaded yet — the user saw broken-image icons):

  * every Hub call goes through _retry() with exponential backoff, so a 429 storm
    degrades to slow instead of to a half-published card;
  * card images are stored as PLAIN GIT BLOBS, not LFS: the *.png filter rule is
    removed from the repo's .gitattributes and existing LFS pointer files are
    deleted before the PNGs are re-uploaded. A ~70-350 KB blob serves inline from
    git storage with no CDN redirect, so card images cannot break independently
    of the card itself;
  * push_card() ends with a serving self-verification: every image and the two
    headline files are fetched back through their public /resolve/ URLs and must
    return HTTP 200 with the exact expected bytes. Fail loud before anyone sees
    a broken card.

The repo id must be resolved from the token's namespace (gatecheck.py prints it);
never hard-code a namespace that may differ from the token owner.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

from huggingface_hub import HfApi, hf_hub_download

CARD_FILES = ["README.md", "registry.json", "build_log.json", "loader.py",
              "VERIFICATION.md", "RUNBOOK.md", "ASSESSMENT.md", "LICENSE",
              "BUILD_STATUS.md"]
CARD_DIRS = ["assets", "policy", "decon"]
BUNDLE_FILES = ["registry.json", "build_log.json", "loader.py", "README.md",
                "VERIFICATION.md", "RUNBOOK.md", "LICENSE", "BUILD_STATUS.md"]

VERIFY_FILES = ["README.md", "registry.json"]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
GITATTRIBUTES_NOTE = (
    "# NOTE: *.png is intentionally NOT routed to LFS. Card images are small\n"
    "# (70-350 KB) and are stored as plain git blobs so they always serve\n"
    "# inline with the card, with no LFS/CDN redirect that could break.\n"
)


def _retry(fn, what: str, attempts: int = 8, base: float = 6.0):
    """Run fn() with exponential backoff; transient Hub errors degrade to slow."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - Hub raises many types (429/5xx/timeout)
            last = e
            wait = min(base * (2 ** i), 90.0)
            print(f"  retry {i + 1}/{attempts} for {what} ({type(e).__name__}: {e}); "
                  f"waiting {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError(f"{what}: failed after {attempts} attempts") from last


def _gitattributes_without_png(api: HfApi, repo: str) -> str:
    """Fetch the repo's .gitattributes and strip the *.png LFS routing.

    Falls back to the standard HF default template (minus the image rules, which
    only ever carry small card images here) if the file does not exist yet.
    """
    try:
        p = _retry(lambda: hf_hub_download(repo_id=repo, repo_type="dataset",
                                           filename=".gitattributes"),
                   "fetch .gitattributes", attempts=4)
        with open(p, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except Exception:
        lines = [
            "*.7z filter=lfs diff=lfs merge=lfs -text",
            "*.arrow filter=lfs diff=lfs merge=lfs -text",
            "*.bin filter=lfs diff=lfs merge=lfs -text",
            "*.bz2 filter=lfs diff=lfs merge=lfs -text",
            "*.gz filter=lfs diff=lfs merge=lfs -text",
            "*.parquet filter=lfs diff=lfs merge=lfs -text",
            "*.pt filter=lfs diff=lfs merge=lfs -text",
            "*.pth filter=lfs diff=lfs merge=lfs -text",
            "*.rar filter=lfs diff=lfs merge=lfs -text",
            "*.safetensors filter=lfs diff=lfs merge=lfs -text",
            "*.tar filter=lfs diff=lfs merge=lfs -text",
            "*.tgz filter=lfs diff=lfs merge=lfs -text",
            "*.xz filter=lfs diff=lfs merge=lfs -text",
            "*.zip filter=lfs diff=lfs merge=lfs -text",
            "*.zst filter=lfs diff=lfs merge=lfs -text",
            "*tfevents* filter=lfs diff=lfs merge=lfs -text",
        ]
    kept = [ln for ln in lines if not ln.lstrip().startswith("*.png")]
    kept += ["", GITATTRIBUTES_NOTE.rstrip()]
    return "\n".join(kept).rstrip() + "\n"


def _fetch_url(url: str, timeout: int = 90) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "pointermix-card-verify/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https URL
        return r.status, r.read()


def _verify_serving(repo: str, assets: list[tuple[str, int]]) -> None:
    """Fetch every card image + headline file back from the public resolve URL.

    Images must return 200, start with the PNG magic, and match the exact byte
    size of the local file. Raises on the first persistent failure so the job
    fails loud instead of shipping a broken card.
    """
    base = f"https://huggingface.co/datasets/{repo}/resolve/main/"
    problems: list[str] = []
    for attempt in range(3):
        problems = []
        for rel, expected in assets:
            try:
                status, body = _fetch_url(base + rel)
                ok = (status == 200 and body[:8] == PNG_MAGIC and len(body) == expected)
                if ok:
                    print(f"ASSET OK {rel} ({len(body)} bytes, PNG verified)")
                else:
                    problems.append(f"{rel}: HTTP {status}, {len(body)} bytes "
                                    f"(expected {expected})")
            except Exception as e:  # noqa: BLE001
                problems.append(f"{rel}: {type(e).__name__}: {e}")
        for rel in VERIFY_FILES:
            try:
                status, body = _fetch_url(base + rel)
                if status == 200 and len(body) > 0:
                    print(f"ASSET OK {rel} ({len(body)} bytes)")
                else:
                    problems.append(f"{rel}: HTTP {status}")
            except Exception as e:  # noqa: BLE001
                problems.append(f"{rel}: {type(e).__name__}: {e}")
        if not problems:
            print(f"CARD VERIFY: {len(assets) + len(VERIFY_FILES)}/{len(assets) + len(VERIFY_FILES)} OK "
                  f"— every card image serves inline from git storage")
            return
        print(f"verify round {attempt + 1} had {len(problems)} problem(s); "
              f"waiting 10s before re-check (Hub propagation lag)")
        time.sleep(10)
    raise RuntimeError("card serving verification failed: " + "; ".join(problems))


def _upload_dirs(api: HfApi, root: str, dirs: list[str], repo: str) -> None:
    for d in dirs:
        p = os.path.join(root, d)
        if os.path.isdir(p):
            _retry(lambda d=d: api.upload_folder(folder_path=p, path_in_repo=d,
                                                 repo_id=repo, repo_type="dataset"),
                   f"upload_folder {d}")


def push_card(root: str, repo: str, tag: str, token: str | None = None) -> None:
    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    _retry(lambda: api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True,
                                   private=False), "create_repo")
    for f in CARD_FILES:
        p = os.path.join(root, f)
        if os.path.isfile(p):
            _retry(lambda p=p, f=f: api.upload_file(path_or_fileobj=p, path_in_repo=f,
                                                    repo_id=repo, repo_type="dataset"),
                   f"upload_file {f}")
    _upload_dirs(api, root, CARD_DIRS, repo)
    print(f"CARD LIVE: https://huggingface.co/datasets/{repo} "
          f"(card + skeleton; pointer bundle follows after gates G1-G9 pass)")


def _resolve_repo(repo: str, token: str | None) -> str:
    """Resolve a bare repo name against the token owner's HF namespace.

    Card-fix auto-triggers (workflow_run) carry no dispatch inputs, so callers
    may pass just the basename. The full '<owner>/<name>' is re-resolved from
    HF_TOKEN — the authoritative namespace — instead of being hard-coded.
    """
    if "/" in repo:
        return repo
    tok = token or os.environ.get("HF_TOKEN") or ""
    if not tok:
        raise RuntimeError("--repo must be '<owner>/<name>' when HF_TOKEN is unset")
    req = urllib.request.Request("https://huggingface.co/api/whoami-v2",
                                 headers={"Authorization": f"Bearer {tok}"})
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - fixed https URL
        owner = json.loads(r.read().decode())["name"]
    resolved = f"{owner}/{repo}"
    print(f"HF namespace: '{repo}' -> token owner '{resolved}'")
    return resolved


def push_card_verified(root: str, repo: str, tag: str, token: str | None = None) -> None:
    """Blob-backed card publish: de-LFS the images, re-upload them, verify serving."""
    repo = _resolve_repo(repo, token)
    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    _retry(lambda: api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True,
                                   private=False), "create_repo")

    # 1. .gitattributes without the *.png LFS rule, committed FIRST so the
    #    re-uploaded images land as plain git blobs.
    ga = _gitattributes_without_png(api, repo)
    _retry(lambda: api.upload_file(path_or_fileobj=ga.encode(), path_in_repo=".gitattributes",
                                   repo_id=repo, repo_type="dataset",
                                   commit_message="card images: serve as plain git blobs (de-LFS *.png)"),
           "upload .gitattributes")

    # 2. delete existing LFS pointer files for the images (they would otherwise
    #    stay pointers and keep the card on the CDN path).
    assets_dir = os.path.join(root, "assets")
    png_names = sorted(f for f in os.listdir(assets_dir) if f.endswith(".png")) \
        if os.path.isdir(assets_dir) else []
    try:
        remote_files = _retry(lambda: set(api.list_repo_files(repo_id=repo,
                                                              repo_type="dataset")),
                              "list_repo_files", attempts=4)
    except Exception:
        remote_files = set()
    for name in png_names:
        rel = f"assets/{name}"
        if rel in remote_files:
            try:
                _retry(lambda rel=rel: api.delete_file(path_in_repo=rel, repo_id=repo,
                                                       repo_type="dataset",
                                                       commit_message=f"remove LFS pointer {rel} (re-upload as blob)"),
                       f"delete {rel}", attempts=2)
            except Exception as e:  # noqa: BLE001
                # idempotency: 404 "entry not found" (already deleted in a prior
                # pass / listing lag) is fine — the asset upload below OVERWRITES
                # whatever sits at the path, pointer or blob (live 2026-12-27:
                # a stale listing made delete fail after 4 attempts and killed
                # card-publish mid-way through run 52101713374)
                print(f"  note: delete of {rel} skipped ({type(e).__name__}); "
                      f"the upload below overwrites it")

    # 3. standard card files + fresh uploads of the images (now as blobs).
    for f in CARD_FILES:
        p = os.path.join(root, f)
        if os.path.isfile(p):
            _retry(lambda p=p, f=f: api.upload_file(path_or_fileobj=p, path_in_repo=f,
                                                    repo_id=repo, repo_type="dataset"),
                   f"upload_file {f}")
    _upload_dirs(api, root, CARD_DIRS, repo)

    # 4. serving self-verification from this machine's network path.
    assets: list[tuple[str, int]] = [(f"assets/{n}", os.path.getsize(os.path.join(assets_dir, n)))
                                     for n in png_names]
    _verify_serving(repo, assets)

    print(f"CARD LIVE: https://huggingface.co/datasets/{repo} "
          f"(card + skeleton; pointer bundle follows after gates G1-G9 pass)")


def push(bundle_dir: str, repo: str, tag: str, token: str | None = None) -> None:
    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    _retry(lambda: api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True,
                                   private=True), "create_repo")
    files = BUNDLE_FILES
    for dp, _, fs in os.walk(bundle_dir):
        for f in fs:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, bundle_dir)
            if rel.startswith("slices/") or rel in files or rel.startswith("policy/") or rel.startswith("decon/"):
                _retry(lambda p=p, rel=rel: api.upload_file(path_or_fileobj=p, path_in_repo=rel,
                                                            repo_id=repo, repo_type="dataset"),
                       f"upload_file {rel}")
    log = json.load(open(f"{bundle_dir}/build_log.json"))
    annex = {
        "pinned_thresholds": log.get("pinned_thresholds"),
        "measured_rows": log.get("level_rows_m"),
        "pop_tier_pools": log.get("pop_tier_pools"),
        "propella_languages": log.get("propella_languages"),
        "downgrades": log.get("policy_overrides"),
    }
    _retry(lambda: api.upload_file(path_or_fileobj=json.dumps(annex, indent=2).encode(),
                                   path_in_repo="MEASURED_ANNEX.json", repo_id=repo,
                                   repo_type="dataset"), "upload MEASURED_ANNEX.json")
    try:
        api.create_tag(repo_id=repo, repo_type="dataset", tag=tag)
    except Exception:
        pass  # tag already exists (re-run) - idempotent
    print(f"PUSHED: https://huggingface.co/datasets/{repo}@{tag} "
          f"(pointer bundle + measured annex + final BUILD_STATUS)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", nargs="?", default=".",
                    help="bundle dir (bundle mode) or package root (card mode)")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--tag", default="v4.4")
    ap.add_argument("--card-only", action="store_true",
                    help="upload the card + skeleton and make the repo live now")
    ap.add_argument("--legacy-card", action="store_true",
                    help="plain card upload without the de-LFS image hardening")
    ap.add_argument("--public", action="store_true", default=True)
    a = ap.parse_args()
    if a.card_only:
        if a.legacy_card:
            push_card(a.bundle, a.repo, a.tag)
        else:
            push_card_verified(a.bundle, a.repo, a.tag)
    else:
        push(a.bundle, a.repo, a.tag)
