"""Run correctness races and stepped load against the v2 platform API."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from random import Random
from time import perf_counter
from uuid import uuid4

import httpx


def percentile(ascending: list[float], pct: float) -> float | None:
    if not ascending:
        return None
    return round(ascending[math.ceil(pct * len(ascending)) - 1], 2)


def levels(value: str) -> list[int]:
    try:
        result = [int(part.strip()) for part in value.split(",")]
        if not result or any(level < 1 for level in result):
            raise ValueError
        return result
    except ValueError as error:
        raise argparse.ArgumentTypeError("levels must be comma-separated positive integers") from error


def metrics(counts: Counter[str], latencies: list[float]) -> dict:
    ascending = sorted(latencies)
    attempts = sum(counts.values())
    successes = sum(count for status, count in counts.items() if status.isdigit() and 200 <= int(status) < 300)
    return {
        "attempts": attempts, "successes": successes, "status_counts": dict(sorted(counts.items())),
        "error_rate_pct": round((attempts - successes) * 100 / attempts, 2) if attempts else 0.0,
        "p50_ms": percentile(ascending, .5), "p95_ms": percentile(ascending, .95),
        "p99_ms": percentile(ascending, .99),
    }


def ticket_body(workspace: str) -> dict:
    return {"workspaceId": workspace, "title": "Load test ticket", "description": "Platform load test",
            "priority": "P2_MEDIUM"}


async def create_ticket(client: httpx.AsyncClient, workspace: str) -> int:
    response = await client.post("/api/v2/tickets", json=ticket_body(workspace),
                                 headers={"X-Idempotency-Key": uuid4().hex})
    return response.raise_for_status().json()["data"]["id"]


async def race(client: httpx.AsyncClient, path: str, concurrency: int, **kwargs) -> dict:
    counts: Counter[str] = Counter()
    duplicates = 0

    async def request() -> None:
        nonlocal duplicates
        try:
            response = await client.post(path, **kwargs)
            counts[str(response.status_code)] += 1
            if response.status_code == 409:
                try:
                    if response.json().get("code") == "DUPLICATE_REQUEST":
                        duplicates += 1
                except (ValueError, AttributeError):
                    pass
        except httpx.HTTPError as error:
            counts[type(error).__name__] += 1

    await asyncio.gather(*(request() for _ in range(concurrency)))
    return {"attempts": sum(counts.values()), "status_counts": dict(sorted(counts.items())),
            "200": counts["200"], "409": counts["409"], "409_duplicate_request": duplicates,
            "5xx": sum(count for status, count in counts.items() if status.isdigit() and 500 <= int(status) < 600)}


async def stage(url: str, token: str, workspace: str, ticket_id: int, concurrency: int,
                seconds: float, mixed: bool) -> dict:
    counts = {operation: Counter() for operation in ("read", "create", "comment")}
    latencies: dict[str, list[float]] = {operation: [] for operation in counts}
    limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=url, headers={"Authorization": f"Bearer {token}"},
                                 timeout=12, limits=limits, trust_env=False) as client:
        start = perf_counter()
        deadline = start + seconds

        async def drive(worker: int) -> None:
            random = Random(worker)
            while perf_counter() < deadline:
                choice = random.random() if mixed else 0
                operation = "read" if choice < .70 else "create" if choice < .85 else "comment"
                started = perf_counter()
                try:
                    if operation == "read":
                        response = await client.get(f"/api/v2/tickets/{ticket_id}")
                    elif operation == "create":
                        response = await client.post("/api/v2/tickets", json=ticket_body(workspace),
                                                     headers={"X-Idempotency-Key": uuid4().hex})
                    else:
                        response = await client.post(f"/api/v2/tickets/{ticket_id}/comments",
                                                     json={"content": "Load test comment", "commentType": "COMMENT"})
                    counts[operation][str(response.status_code)] += 1
                except httpx.HTTPError as error:
                    counts[operation][type(error).__name__] += 1
                finally:
                    latencies[operation].append((perf_counter() - started) * 1000)

        await asyncio.gather(*(drive(worker) for worker in range(concurrency)))
        elapsed = perf_counter() - start
    operations = {name: metrics(counts[name], latencies[name]) for name in counts if mixed or name == "read"}
    combined = sum(counts.values(), Counter())
    result = metrics(combined, [latency for values in latencies.values() for latency in values])
    result.update({"concurrency": concurrency, "offer_window_s": seconds, "duration_s": round(elapsed, 3),
                   "qps": round(result["attempts"] / elapsed, 2), "operations": operations})
    return result


async def run(args: argparse.Namespace) -> dict:
    run_id = uuid4().hex
    workspace = f"load-v2-{run_id}"
    email = f"load-v2-{run_id}@example.com"
    password = f"Load-{uuid4().hex}-aA1!"
    admin = {"Authorization": f"Bearer {args.admin_token}"}
    limits = httpx.Limits(max_connections=args.race_concurrency + 16,
                          max_keepalive_connections=args.race_concurrency)
    async with httpx.AsyncClient(base_url=args.url, timeout=12, limits=limits, trust_env=False) as client:
        prefix = f"/api/knowledge/workspaces/{workspace}"
        (await client.put(prefix, headers=admin)).raise_for_status()
        account = (await client.post("/api/knowledge/auth/register", json={"email": email, "password": password})).raise_for_status().json()
        account_id = account["id"]
        (await client.put(f"{prefix}/members/{account_id}", headers=admin, json={"role": "EDITOR"})).raise_for_status()
        (await client.post(f"/api/v2/rbac/accounts/{account_id}/roles", headers=admin,
                           json={"roleCode": "SUPPORT_AGENT"})).raise_for_status()
        login = (await client.post("/api/v2/auth/login", json={"username": email, "password": password})).raise_for_status().json()
        token = login["data"]["accessToken"]
        client.headers["Authorization"] = f"Bearer {token}"
        seed_id = await create_ticket(client, workspace)
        (await client.get(f"/api/v2/tickets/{seed_id}")).raise_for_status()
        idempotency = await race(client, "/api/v2/tickets", args.race_concurrency,
                                 json=ticket_body(workspace), headers={"X-Idempotency-Key": uuid4().hex})
        claim_id = await create_ticket(client, workspace)
        claim = await race(client, f"/api/v2/tickets/{claim_id}/claim", args.race_concurrency)
        reads = [await stage(args.url, token, workspace, seed_id, level, args.seconds, False)
                 for level in args.read_levels]
        mixed = [await stage(args.url, token, workspace, seed_id, level, args.seconds, True)
                 for level in args.mixed_levels]
        status_response = await client.get("/api/v2/rag/status")
        status_response.raise_for_status()
        rag_status = status_response.json()["data"]
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "url": args.url, "run_id": run_id,
            "workspace": workspace, "account_id": account_id, "seed_ticket_id": seed_id,
            "race_concurrency": args.race_concurrency, "races": {"idempotency": idempotency, "claim": claim},
            "read_stages": reads, "mixed_stages": mixed, "rag_status": rag_status}


def markdown(report: dict) -> str:
    lines = ["# V2 platform load report", "", f"Workspace: `{report['workspace']}`", "",
             "| Race | Attempts | 200 | 409 | 409 DUPLICATE_REQUEST | 5xx |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, result in report["races"].items():
        lines.append(f"| {name} | {result['attempts']} | {result['200']} | {result['409']} | {result['409_duplicate_request']} | {result['5xx']} |")
    lines += ["", "| Suite | Concurrency | Attempts | QPS | Error % | P50 ms | P95 ms | P99 ms |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for suite, key in (("Read", "read_stages"), ("Mixed", "mixed_stages")):
        for stage_result in report[key]:
            lines.append(f"| {suite} | {stage_result['concurrency']} | {stage_result['attempts']} | {stage_result['qps']} | {stage_result['error_rate_pct']} | {stage_result['p50_ms']} | {stage_result['p95_ms']} | {stage_result['p99_ms']} |")
    lines += ["", "Latencies include all completed attempts, including errors. QPS uses elapsed time including in-flight requests after the offer window.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18082")
    parser.add_argument("--admin-token", default=os.environ.get("KNOWLEDGE_API_TOKEN"))
    parser.add_argument("--read-levels", type=levels, default=levels("50,100,200"))
    parser.add_argument("--mixed-levels", type=levels, default=levels("50,100"))
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--race-concurrency", type=int, default=50)
    parser.add_argument("--report-json", default="eval/reports/java-v2-load-report.json")
    parser.add_argument("--report-md", default="eval/reports/java-v2-load-report.md")
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    if not args.admin_token:
        parser.error("--admin-token or KNOWLEDGE_API_TOKEN is required")
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.race_concurrency < 1:
        parser.error("seconds and race concurrency must be positive")
    report = asyncio.run(run(args))
    summary = markdown(report)
    for path in (Path(args.report_json), Path(args.report_md)):
        path.parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(args.report_md).write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
