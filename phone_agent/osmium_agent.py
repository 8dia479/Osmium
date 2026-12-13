#!/usr/bin/env python3
"""Osmium phone agent (Termux/Arena prototype).

GitHub-based asynchronous job transport prototype.

SECURITY:
- Never exposes an unrestricted remote shell.
- Executes ONLY allowlisted tasks.
- Never prints or stores tokens/credentials.
- Reads credentials from environment variables (GITHUB_TOKEN / GH_TOKEN) only.

Usage examples:
  # harmless connectivity test (no jobs executed)
  python3 phone_agent/osmium_agent.py --connectivity-test --transport github --repo 8dia479/Osmium

  # dry-run over local file queue
  python3 phone_agent/osmium_agent.py --mode dry-run --transport file --jobs-dir phone_agent/sample_jobs

  # real local file-queue run (executes allowlisted jobs)
  python3 phone_agent/osmium_agent.py --mode run --transport file --jobs-dir phone_agent/sample_jobs

  # Termux polling (GitHub issues transport)
  python3 phone_agent/osmium_agent.py --mode run --transport github --repo 8dia479/Osmium --label osmium-phone-job --poll-interval 30
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ALLOWLISTED_TASKS = {
    "connectivity_test",
    "build",
    "test",
    "bench",
    "run_example",
}

ALLOWED_BENCHES = {
    "bench_matmul": "build/bin/bench_matmul",
    "bench_training": "build/bin/bench_training",
    "bench_arch": "build/bin/bench_arch",
}

ALLOWED_EXAMPLES = {
    "train_tiny": "build/bin/osmium_train_tiny",
    "train_char_lm": "build/bin/train_char_lm",
}

ALLOWED_MAKE_TARGETS = {"all", "test", "examples", "benchmarks", "clean"}


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def utc_now_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def eprint(*a: object) -> None:
    print(*a, file=sys.stderr)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def safe_job_id(job_id: str) -> str:
    # conservative: allow only simple ids
    ok = []
    for c in job_id:
        if c.isalnum() or c in ("-", "_", ".", ":", "T", "Z"):
            ok.append(c)
        else:
            ok.append("_")
    s = "".join(ok).strip("._")
    return s[:128] or "job"


def get_token() -> Optional[str]:
    # Never print token. Environment only.
    for k in ("OSMIUM_GITHUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
        v = os.environ.get(k)
        if v:
            return v
    return None


def gh_api_request(method: str, url: str, token: Optional[str], payload: Optional[dict] = None, timeout: int = 20) -> Tuple[int, dict]:
    data = None
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "osmium-phone-agent/0.1",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(body) if body else {}
            except Exception:
                return resp.status, {"raw": body}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(body) if body else {}
        except Exception:
            obj = {"raw": body}
        return e.code, obj
    except Exception as e:
        return 0, {"error": str(e)}


def github_connectivity_test(repo: str, token: Optional[str]) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "ts": utc_now_iso(),
        "repo": repo,
        "has_token_env": bool(token),
        "api_root": None,
        "repo_access": None,
    }
    status, obj = gh_api_request("GET", "https://api.github.com", token, timeout=15)
    result["api_root"] = {"status": status, "ok": status == 200, "message": obj.get("current_user_url") or obj.get("error") or obj.get("message")}
    status2, obj2 = gh_api_request("GET", f"https://api.github.com/repos/{repo}", token, timeout=15)
    result["repo_access"] = {
        "status": status2,
        "ok": status2 == 200,
        "full_name": obj2.get("full_name"),
        "private": obj2.get("private"),
        "message": obj2.get("message") or obj2.get("error"),
    }
    result["overall_ok"] = bool(result["api_root"].get("ok")) and bool(result["repo_access"].get("ok"))
    return result


def local_system_info() -> Dict[str, Any]:
    return {
        "ts": utc_now_iso(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cwd": os.getcwd(),
        "user": os.environ.get("USER") or os.environ.get("USERNAME"),
        "is_termux": bool(os.environ.get("PREFIX", "").startswith("/data/data/com.termux")),
    }


def run_cmd(cmd: List[str], cwd: Path, timeout_s: int) -> Dict[str, Any]:
    started = utc_now_iso()
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout_s)
        return {
            "cmd": cmd,
            "cwd": str(cwd),
            "exit_code": proc.returncode,
            "ok": proc.returncode == 0,
            "stdout": proc.stdout[-20000:],
            "stderr": proc.stderr[-20000:],
            "started_at": started,
            "duration_s": round(time.time() - t0, 3),
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else (e.stdout or b"").decode("utf-8", errors="replace")
        err = (e.stderr or "") if isinstance(e.stderr, str) else (e.stderr or b"").decode("utf-8", errors="replace")
        return {
            "cmd": cmd,
            "cwd": str(cwd),
            "exit_code": None,
            "ok": False,
            "stdout": out[-20000:],
            "stderr": (err + "\n[TIMEOUT]").strip()[-20000:],
            "started_at": started,
            "duration_s": round(time.time() - t0, 3),
            "timed_out": True,
        }


def validate_job(job: Dict[str, Any]) -> Tuple[bool, str]:
    if not isinstance(job, dict):
        return False, "job is not an object"
    job_id = job.get("job_id")
    task = job.get("task")
    if not isinstance(job_id, str) or not job_id:
        return False, "missing job_id"
    if task not in ALLOWLISTED_TASKS:
        return False, f"task not allowlisted: {task!r}"
    if not isinstance(job.get("args", {}), dict):
        return False, "args must be object"
    # explicit deny
    if "shell" in job or "command" in job.get("args", {}):
        return False, "arbitrary command fields are not allowed"
    if task == "bench":
        name = job.get("args", {}).get("name")
        if name not in ALLOWED_BENCHES:
            return False, f"bench not allowlisted: {name!r}"
    if task == "run_example":
        name = job.get("args", {}).get("name")
        if name not in ALLOWED_EXAMPLES:
            return False, f"example not allowlisted: {name!r}"
    if task == "build":
        target = job.get("args", {}).get("make_target", "all")
        if target not in ALLOWED_MAKE_TARGETS:
            return False, f"make_target not allowlisted: {target!r}"
    return True, "ok"


def execute_job(job: Dict[str, Any], repo_root: Path, dry_run: bool) -> Dict[str, Any]:
    ok, msg = validate_job(job)
    job_id = safe_job_id(str(job.get("job_id", "unknown")))
    result: Dict[str, Any] = {
        "job_id": job.get("job_id"),
        "task": job.get("task"),
        "status": "invalid" if not ok else "planned",
        "validation": msg,
        "dry_run": dry_run,
        "started_at": utc_now_iso(),
        "finished_at": None,
        "system": local_system_info(),
        "steps": [],
    }
    if not ok:
        result["finished_at"] = utc_now_iso()
        return result

    task = job["task"]
    args = job.get("args", {})
    timeout_s = int(args.get("timeout_s", 600))
    timeout_s = max(10, min(timeout_s, 3600))

    plan: List[List[str]] = []
    if task == "connectivity_test":
        # harmless local checks only
        plan = [[sys.executable, "--version"]]
    elif task == "build":
        target = args.get("make_target", "all")
        plan = [["make", f"-j{args.get('jobs', 2)}", target]]
    elif task == "test":
        plan = [["make", f"-j{args.get('jobs', 2)}", "test"]]
    elif task == "bench":
        name = args["name"]
        plan = [["make", f"-j{args.get('jobs', 2)}", name], [ALLOWED_BENCHES[name]]]
    elif task == "run_example":
        name = args["name"]
        bin_path = ALLOWED_EXAMPLES[name]
        plan = [["make", f"-j{args.get('jobs', 2)}", name], [bin_path]]

    result["planned_commands"] = plan
    if dry_run:
        result["status"] = "dry_run_ok"
        result["finished_at"] = utc_now_iso()
        return result

    all_ok = True
    for cmd in plan:
        # Refuse any suspicious command shape (should never happen with allowlist).
        if not cmd or any(not isinstance(x, str) for x in cmd):
            step = {"ok": False, "error": "invalid command shape", "cmd": cmd}
            result["steps"].append(step)
            all_ok = False
            break
        step = run_cmd(cmd, cwd=repo_root, timeout_s=timeout_s)
        result["steps"].append(step)
        if not step.get("ok"):
            all_ok = False
            break

    result["status"] = "succeeded" if all_ok else "failed"
    result["finished_at"] = utc_now_iso()
    return result


# ---------------- file transport ----------------

def file_list_jobs(jobs_dir: Path) -> List[Dict[str, Any]]:
    jobs = []
    if not jobs_dir.exists():
        return jobs
    for p in sorted(jobs_dir.glob("*.json")):
        try:
            obj = load_json(p)
            if isinstance(obj, dict):
                obj["_source_path"] = str(p)
                jobs.append(obj)
        except Exception as e:
            jobs.append({"job_id": p.name, "task": None, "_source_path": str(p), "_parse_error": str(e)})
    return jobs


def file_claim(job: Dict[str, Any], state_dir: Path, agent_id: str, ttl_s: int) -> Tuple[bool, Path]:
    job_id = safe_job_id(str(job.get("job_id")))
    lease_path = state_dir / "leases" / f"{job_id}.lease.json"
    now = utc_now()
    if lease_path.exists():
        try:
            lease = load_json(lease_path)
            exp = dt.datetime.strptime(lease.get("expires_at"), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
            if exp > now and lease.get("status") in ("claimed", "running"):
                return False, lease_path
        except Exception:
            pass
    lease = {
        "job_id": job.get("job_id"),
        "agent_id": agent_id,
        "status": "claimed",
        "claimed_at": utc_now_iso(),
        "expires_at": (now + dt.timedelta(seconds=ttl_s)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "heartbeat_at": utc_now_iso(),
    }
    write_json(lease_path, lease)
    return True, lease_path


def file_write_result(job: Dict[str, Any], state_dir: Path, result: Dict[str, Any]) -> Path:
    job_id = safe_job_id(str(job.get("job_id")))
    out = state_dir / "results" / f"{job_id}.result.json"
    write_json(out, result)
    return out


# ---------------- github transport (issues) ----------------

def gh_list_jobs(repo: str, label: str, token: Optional[str]) -> List[Dict[str, Any]]:
    # read-only; lists open issues with label
    url = f"https://api.github.com/repos/{repo}/issues?state=open&labels={urllib.request.quote(label)}&per_page=20"
    status, obj = gh_api_request("GET", url, token, timeout=20)
    if status != 200 or not isinstance(obj, list):
        return [{"_error": f"list failed status={status}", "_detail": obj}]
    jobs = []
    for issue in obj:
        body = issue.get("body") or ""
        payload = None
        # parse ```json ... ``` block
        marker = "```json"
        if marker in body:
            try:
                chunk = body.split(marker, 1)[1].split("```", 1)[0]
                payload = json.loads(chunk)
            except Exception:
                payload = None
        if isinstance(payload, dict):
            payload.setdefault("job_id", f"issue-{issue.get('number')}")
            payload["_issue_number"] = issue.get("number")
            payload["_issue_url"] = issue.get("html_url")
            jobs.append(payload)
        else:
            jobs.append({
                "job_id": f"issue-{issue.get('number')}",
                "task": None,
                "_issue_number": issue.get("number"),
                "_issue_url": issue.get("html_url"),
                "_parse_error": "no valid ```json``` job payload found",
            })
    return jobs


def gh_post_comment(repo: str, issue_number: int, token: Optional[str], body: str, dry_run: bool) -> Dict[str, Any]:
    if dry_run:
        return {"ok": True, "dry_run": True, "action": "post_comment", "issue": issue_number}
    url = f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments"
    status, obj = gh_api_request("POST", url, token, payload={"body": body}, timeout=20)
    return {"ok": status in (200, 201), "status": status, "id": obj.get("id"), "message": obj.get("message")}


def gh_has_lease_comment(repo: str, issue_number: int, job_id: str, token: Optional[str]) -> Optional[Dict[str, Any]]:
    url = f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments?per_page=50"
    status, obj = gh_api_request("GET", url, token, timeout=20)
    if status != 200 or not isinstance(obj, list):
        return None
    needle = f"<!-- osmium-lease:{job_id}:"
    for c in obj:
        body = c.get("body") or ""
        if needle in body and "status=claimed" in body:
            return {"by": (c.get("user") or {}).get("login"), "id": c.get("id"), "body": body}
    return None


def make_lease_comment(job_id: str, agent_id: str, lease_id: str, ttl_s: int) -> str:
    expires = (utc_now() + dt.timedelta(seconds=ttl_s)).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {"job_id": job_id, "agent_id": agent_id, "lease_id": lease_id, "claimed_at": utc_now_iso(), "expires_at": expires, "status": "claimed"}
    return f"<!-- osmium-lease:{job_id}:{lease_id} status=claimed -->\n```json\n{json.dumps(payload, indent=2, sort_keys=True)}\n```"


def make_result_comment(job_id: str, agent_id: str, result: Dict[str, Any]) -> str:
    # do not include giant stdout in comment; keep summary
    summary = dict(result)
    steps = []
    for s in summary.get("steps", []):
        ss = dict(s)
        if isinstance(ss.get("stdout"), str) and len(ss["stdout"]) > 4000:
            ss["stdout"] = ss["stdout"][-4000:] + "\n...[truncated]..."
        if isinstance(ss.get("stderr"), str) and len(ss["stderr"]) > 4000:
            ss["stderr"] = ss["stderr"][-4000:] + "\n...[truncated]..."
        steps.append(ss)
    summary["steps"] = steps
    return f"<!-- osmium-result:{job_id}:{agent_id} -->\n```json\n{json.dumps(summary, indent=2, sort_keys=True)}\n```"


def process_jobs(jobs: List[Dict[str, Any]], args: argparse.Namespace, repo_root: Path, state_dir: Path) -> int:
    agent_id = args.agent_id or f"osmium-agent-{platform.node() or 'unknown'}"
    processed = 0
    for job in jobs:
        if "_error" in job:
            eprint("Job list error:", job["_error"])
            continue
        job_id = safe_job_id(str(job.get("job_id", "unknown")))
        state_path = state_dir / "state" / f"{job_id}.json"

        # dedup / resumability
        if state_path.exists():
            prev = load_json(state_path)
            if prev.get("status") in ("succeeded", "dry_run_ok"):
                print(f"[skip] {job_id}: already completed ({prev.get('status')})")
                continue
            if prev.get("status") == "running":
                print(f"[skip] {job_id}: marked running locally (possible crash); inspect state file")
                continue

        valid, msg = validate_job(job)
        if not valid:
            print(f"[invalid] {job_id}: {msg}")
            result = {"job_id": job.get("job_id"), "status": "invalid", "validation": msg, "ts": utc_now_iso()}
            write_json(state_path, result)
            if args.transport == "file":
                file_write_result(job, state_dir, result)
            continue

        ttl_s = int(job.get("lease_ttl_s", 900))
        lease_id = hashlib.sha256(f"{job_id}|{agent_id}|{utc_now_iso()}".encode()).hexdigest()[:16]

        # claim
        if args.transport == "file":
            ok_claim, lease_path = file_claim(job, state_dir, agent_id, ttl_s)
            if not ok_claim:
                print(f"[skip] {job_id}: active lease exists ({lease_path})")
                continue
        elif args.transport == "github":
            issue_number = job.get("_issue_number")
            if not isinstance(issue_number, int):
                print(f"[skip] {job_id}: missing issue number")
                continue
            existing = gh_has_lease_comment(args.repo, issue_number, str(job.get("job_id")), get_token())
            if existing and not args.force:
                print(f"[skip] {job_id}: lease comment exists")
                continue
            comment = make_lease_comment(str(job.get("job_id")), agent_id, lease_id, ttl_s)
            lease_res = gh_post_comment(args.repo, issue_number, get_token(), comment, dry_run=(args.mode == "dry-run"))
            if not lease_res.get("ok"):
                print(f"[error] {job_id}: failed to claim: {lease_res.get('message') or lease_res.get('status')}")
                continue
        else:
            eprint("unknown transport")
            return 2

        print(f"[claim] {job_id} agent={agent_id} dry_run={args.mode == 'dry-run'}")
        write_json(state_path, {"job_id": job.get("job_id"), "status": "running", "agent_id": agent_id, "lease_id": lease_id, "started_at": utc_now_iso()})

        # execute
        result = execute_job(job, repo_root=repo_root, dry_run=(args.mode == "dry-run"))
        result["agent_id"] = agent_id
        result["lease_id"] = lease_id

        # persist result
        write_json(state_path, result)
        if args.transport == "file":
            out = file_write_result(job, state_dir, result)
            print(f"[result] {job_id}: {result['status']} -> {out}")
        elif args.transport == "github":
            issue_number = job.get("_issue_number")
            comment = make_result_comment(str(job.get("job_id")), agent_id, result)
            post = gh_post_comment(args.repo, issue_number, get_token(), comment, dry_run=(args.mode == "dry-run"))
            print(f"[result] {job_id}: {result['status']} comment_ok={post.get('ok')}")

        processed += 1
        if args.once:
            break
    return processed


def main() -> int:
    ap = argparse.ArgumentParser(description="Osmium phone agent (safe allowlisted job executor)")
    ap.add_argument("--mode", choices=["dry-run", "run"], default="dry-run")
    ap.add_argument("--transport", choices=["file", "github"], default="file")
    ap.add_argument("--jobs-dir", default="phone_agent/sample_jobs")
    ap.add_argument("--state-dir", default="phone_agent/state")
    ap.add_argument("--repo", default="8dia479/Osmium")
    ap.add_argument("--label", default="osmium-phone-job")
    ap.add_argument("--agent-id", default=None)
    ap.add_argument("--poll-interval", type=int, default=30)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--connectivity-test", action="store_true")
    ap.add_argument("--force", action="store_true", help="ignore existing lease comment (dangerous; default off)")
    ap.add_argument("--repo-root", default=".")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    state_dir = (repo_root / args.state_dir).resolve()

    print("== Osmium Phone Agent ==")
    print(json.dumps({"mode": args.mode, "transport": args.transport, "repo": args.repo, "label": args.label, "agent_id": args.agent_id, "ts": utc_now_iso()}, indent=2))

    if args.connectivity_test:
        print("== Connectivity test ==")
        # Local harmless check
        local = local_system_info()
        print(json.dumps({"local": local}, indent=2))
        if args.transport == "github":
            token = get_token()
            gh = github_connectivity_test(args.repo, token)
            print(json.dumps({"github": gh}, indent=2))
            # explicit status distinction
            print("== Connectivity status ==")
            print(f"Arena/sandbox GitHub API access: {'OK' if gh['api_root']['ok'] else 'FAILED/UNKNOWN'}")
            print(f"Repo access ({args.repo}): {'OK' if gh['repo_access']['ok'] else 'FAILED/UNKNOWN'}")
            print("Termux GitHub API access: UNVERIFIED (run this on Termux)")
            print("Actual native AArch64 build/run on Flip6: UNVERIFIED (run this on Flip6)")
        else:
            print("File transport selected: no network API call made.")
            print("Termux GitHub API access: UNVERIFIED (run this on Termux)")
            print("Actual native AArch64 build/run on Flip6: UNVERIFIED (run this on Flip6)")

    # job loop
    while True:
        if args.transport == "file":
            jobs = file_list_jobs((repo_root / args.jobs_dir).resolve())
        elif args.transport == "github":
            jobs = gh_list_jobs(args.repo, args.label, get_token())
        else:
            jobs = []

        if not jobs:
            print("[idle] no jobs found")
        else:
            process_jobs(jobs, args, repo_root, state_dir)

        if args.once or args.transport == "file":
            break
        time.sleep(max(5, args.poll_interval))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
