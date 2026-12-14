#!/usr/bin/env python3
"""Push a folder to a GitHub repository via the REST API (no git needed).

Bootstraps an empty repo (first commit via Contents API), then uploads the whole
folder in a single commit using the Git Data API. Works from networks where
`git push` is blocked but api.github.com is reachable.

Usage:
  # push this repo's contents (code/figs/results/docs) to your own repo:
  set GITHUB_TOKEN=ghp_xxx            # token WITH repo scope, for the target owner
  python scripts/push_repo.py --owner danterie --repo ai-surrogate-uncertainty-quantification- --dir .

  # or pass token explicitly:
  python scripts/push_repo.py --owner danterie --repo my-repo --token ghp_xxx --dir .
"""
import argparse, base64, json, os, subprocess, sys, urllib.request, urllib.error
from pathlib import Path

def get_token(explicit=None):
    if explicit:
        return explicit
    for k in ("GITHUB_TOKEN", "GH_TOKEN"):
        if os.environ.get(k):
            return os.environ[k]
    try:
        out = subprocess.run(["git", "credential", "fill"],
                             input="protocol=https\nhost=github.com\n\n",
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            if line.startswith("password="):
                return line.split("=", 1)[1]
    except Exception:
        pass
    raise SystemExit("No token: set GITHUB_TOKEN or pass --token")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dir", default=".")
    ap.add_argument("--token", default=None)
    ap.add_argument("--message", default="Add AI surrogate + UQ code, report, figures, results")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    token = get_token(args.token)
    H = {"Authorization": f"token {token}", "User-Agent": "cursor",
         "Accept": "application/vnd.github+json"}

    def api(method, path, data=None):
        req = urllib.request.Request("https://api.github.com" + path,
                                     data=json.dumps(data).encode() if data is not None else None,
                                     method=method, headers=H)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                t = r.read().decode()
                return r.status, (json.loads(t) if t else {})
        except urllib.error.HTTPError as e:
            t = e.read().decode()
            try:
                return e.code, json.loads(t)
            except Exception:
                return e.code, {"raw": t}

    stage = Path(args.dir).resolve()
    st, r = api("GET", f"/repos/{args.owner}/{args.repo}")
    if st != 200:
        st, r = api("POST", "/user/repos",
                    {"name": args.repo, "private": args.private, "auto_init": False})
        print("create repo:", st, r.get("full_name") or r.get("message"))
        if st not in (200, 201):
            raise SystemExit("cannot create repo")

    st, ref = api("GET", f"/repos/{args.owner}/{args.repo}/git/ref/heads/main")
    skip = set()
    if st == 200:
        parent = ref["object"]["sha"]
        _, cm = api("GET", f"/repos/{args.owner}/{args.repo}/git/commits/{parent}")
        base_tree = cm["tree"]["sha"]
    else:
        readme = stage / "README.md"
        if not readme.exists():
            raise SystemExit("empty repo and no README.md to bootstrap")
        _, rr = api("PUT", f"/repos/{args.owner}/{args.repo}/contents/README.md",
                    {"message": "Initial commit",
                     "content": base64.b64encode(readme.read_bytes()).decode(),
                     "branch": "main"})
        skip.add("README.md")
        _, ref = api("GET", f"/repos/{args.owner}/{args.repo}/git/ref/heads/main")
        parent = ref["object"]["sha"]
        _, cm = api("GET", f"/repos/{args.owner}/{args.repo}/git/commits/{parent}")
        base_tree = cm["tree"]["sha"]

    entries = []
    files = [p for p in stage.rglob("*") if p.is_file()
             and ".git" not in p.parts and p.relative_to(stage).as_posix() not in skip]
    for p in sorted(files):
        rel = p.relative_to(stage).as_posix()
        _, b = api("POST", f"/repos/{args.owner}/{args.repo}/git/blobs",
                   {"content": base64.b64encode(p.read_bytes()).decode(), "encoding": "base64"})
        entries.append({"path": rel, "mode": "100644", "type": "blob", "sha": b["sha"]})
        print("  +", rel)
    _, t = api("POST", f"/repos/{args.owner}/{args.repo}/git/trees",
               {"tree": entries, "base_tree": base_tree})
    _, cm = api("POST", f"/repos/{args.owner}/{args.repo}/git/commits",
                {"message": args.message, "tree": t["sha"], "parents": [parent]})
    api("PATCH", f"/repos/{args.owner}/{args.repo}/git/refs/heads/main",
        {"sha": cm["sha"], "force": True})
    print(f"\nPUSHED -> https://github.com/{args.owner}/{args.repo}  ({len(entries)+len(skip)} files)")


if __name__ == "__main__":
    main()
