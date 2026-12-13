# Osmium Phone Agent (Termux / GitHub Job Transport Prototype)

Status: **PROTOTYPE / DRY-RUN VERIFIED IN SANDBOX**. Real Flip6/Termux execution is **NOT verified** from Arena.

## Goal

Use GitHub as an asynchronous, authenticated job transport between Arena-side publishing and a Flip6 Termux agent:

1. Arena publishes an allowlisted Osmium job.
2. Flip6 Termux agent polls for pending jobs over HTTPS.
3. Agent downloads only authorized job definitions.
4. Agent executes allowlisted Osmium tasks locally (no unrestricted shell).
5. Agent uploads logs/status/benchmark results/checkpoint metadata.
6. Jobs have IDs, deduplication, leases, heartbeats/timeouts, retry metadata, and resumable local state.

## Security model

- **No unrestricted remote shell.** The agent refuses unknown tasks and arbitrary command fields.
- Allowlisted tasks only: `connectivity_test`, `build`, `test`, `bench` (named), `run_example` (named).
- Credentials are read from environment variables only (`OSMIUM_GITHUB_TOKEN` / `GITHUB_TOKEN` / `GH_TOKEN`). Never hardcode, never commit.
- Job definitions are data (JSON), not shell commands.
- Dry-run mode is supported and is the default.
- Results/logs should be reviewed before sharing publicly.

## Transports

### `file` transport (local, testable)
Jobs are JSON files in `phone_agent/sample_jobs/`. Results/leases/state are written under `phone_agent/state/`.
Use for local dry-runs and CI-like verification.

### `github` transport (prototype)
Jobs are GitHub Issues labeled `osmium-phone-job` containing a fenced ```json``` job payload.
Agent claims by posting a lease comment marker and writes a result comment. Polling is HTTPS via GitHub API.

> Note: this is a prototype. Production use should add cryptographic job signatures, stronger lease/heartbeat semantics, and artifact storage.

## Job schema

See `phone_agent/schema/job.example.json`.

Required fields:
- `job_id` (string, unique)
- `task` (allowlisted)
- `args` (object)

Optional: `created_at`, `lease_ttl_s`, `max_retries`, `timeout_s` in args.

## Commands

Harmless connectivity test (GitHub API read-only):
```bash
python3 phone_agent/osmium_agent.py --connectivity-test --transport github --repo 8dia479/Osmium --once
```

Dry-run local sample jobs:
```bash
python3 phone_agent/osmium_agent.py --mode dry-run --transport file --jobs-dir phone_agent/sample_jobs --once
```

Run local sample jobs (executes allowlisted commands):
```bash
python3 phone_agent/osmium_agent.py --mode run --transport file --jobs-dir phone_agent/sample_jobs --once
```

Termux polling (real device; requires Termux packages and env token):
```bash
export OSMIUM_GITHUB_TOKEN=...   # do NOT commit
python3 phone_agent/osmium_agent.py --mode run --transport github --repo 8dia479/Osmium --label osmium-phone-job --poll-interval 30
```

## Termux setup (documented, not verified here)

Required packages (expected): `python git clang make openssh` (and token env var).
Build uses `make -j2` / project Makefile; see `scripts/build_termux.sh`.

## Verification levels (must be reported separately)

1. **GitHub API access from Arena sandbox** — can be tested here.
2. **GitHub API access from Termux** — must be tested on device.
3. **Actual native AArch64 build/run on Flip6** — must be tested on device.

This prototype does **not** claim (2) or (3) until real device evidence is captured.
