#!/usr/bin/env python3
"""Publish an Osmium phone-agent job (Arena side).

Creates a job JSON file locally, and optionally posts it as a GitHub Issue
with label `osmium-phone-job`. Never prints tokens.

Examples:
  python3 phone_agent/publish_job.py --task connectivity_test --dry-run
  python3 phone_agent/publish_job.py --task build --arg make_target=all --dry-run
  python3 phone_agent/publish_job.py --task test --post-issue --repo 8dia479/Osmium
"""
from __future__ import annotations
import argparse, json, os, sys, urllib.request, urllib.error, datetime as dt


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_token():
    for k in ("OSMIUM_GITHUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
        v = os.environ.get(k)
        if v:
            return v
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--arg", action="append", default=[])
    ap.add_argument("--repo", default="8dia479/Osmium")
    ap.add_argument("--label", default="osmium-phone-job")
    ap.add_argument("--post-issue", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    job_id = args.job_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + args.task
    job_args = {}
    for a in args.arg:
        if "=" not in a:
            print(f"bad --arg {a!r} (expected k=v)", file=sys.stderr)
            return 2
        k, v = a.split("=", 1)
        # simple typed parsing
        if v.isdigit():
            job_args[k] = int(v)
        else:
            job_args[k] = v

    job = {
        "job_id": job_id,
        "version": 1,
        "task": args.task,
        "args": job_args,
        "created_at": now_iso(),
        "created_by": "arena",
        "lease_ttl_s": 900,
        "max_retries": 2,
    }
    body = f"Osmium phone-agent job\n\n```json\n{json.dumps(job, indent=2, sort_keys=True)}\n```\n"
    print(json.dumps(job, indent=2))

    out = args.output
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(job, f, indent=2)
            f.write("\n")
        print(f"[saved] {out}")

    if args.post_issue:
        if args.dry_run:
            print("[dry-run] would create GitHub issue")
            return 0
        token = get_token()
        if not token:
            print("ERROR: no GITHUB_TOKEN/GH_TOKEN/OSMIUM_GITHUB_TOKEN in env", file=sys.stderr)
            return 2
        payload = json.dumps({"title": f"[osmium-phone-job] {job_id}", "body": body, "labels": [args.label]}).encode()
        req = urllib.request.Request(
            f"https://api.github.com/repos/{args.repo}/issues",
            data=payload,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "Content-Type": "application/json", "User-Agent": "osmium-phone-agent/0.1"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                obj = json.loads(resp.read().decode())
                print(f"[created] issue #{obj.get('number')} {obj.get('html_url')}")
        except urllib.error.HTTPError as e:
            print(f"ERROR: issue create failed status={e.code}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
