#!/usr/bin/env python3
"""gpu_claim.py — CLI utility for oversub-v2 (`lease_broker_v2.py` + `sdk/svc_gpu_acquire.py`).

Commands:
  python3 infra/oversub/gpu_claim.py status       --socket /path/to/broker.sock
  python3 infra/oversub/gpu_claim.py health       --socket /path/to/broker.sock
  python3 infra/oversub/gpu_claim.py unquarantine --socket /path/to/broker.sock [--gpus 0,1,2,3]
  python3 infra/oversub/gpu_claim.py run          --socket /path/to/broker.sock --gpus 2 --kind eval -- <command...>
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def uds_http(sock_path: str, method: str, path: str, body: dict | None = None) -> tuple[int, dict | str]:
    conn = http.client.HTTPConnection("localhost", timeout=15.0)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(15.0)
    s.connect(sock_path)
    conn.sock = s
    try:
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return resp.status, json.loads(raw)
        except ValueError:
            return resp.status, raw
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("status", "health"):
        p = sub.add_parser(name)
        p.add_argument("--socket", default=os.environ.get("GPU_LEASE_SOCK", "/run/gpu-lease/broker.sock"))

    u = sub.add_parser("unquarantine")
    u.add_argument("--socket", default=os.environ.get("GPU_LEASE_SOCK", "/run/gpu-lease/broker.sock"))
    u.add_argument("--gpus", default="", help="comma-separated GPU indices (empty = all clean quarantined GPUs)")
    u.add_argument("--force", action="store_true", help="accepted for CLI compatibility (broker verifies clean GPUs)")

    r = sub.add_parser("run")
    r.add_argument("--socket", default=os.environ.get("GPU_LEASE_SOCK", "/run/gpu-lease/broker.sock"))
    r.add_argument("--gpus", type=int, default=1)
    r.add_argument("--kind", default="check", choices=("final", "check", "time", "profile", "auto", "smoke", "compile", "eval"))
    r.add_argument("--task", default="adhoc")
    r.add_argument("--owner", default=os.environ.get("GPU_CLAIM_OWNER", f"cli-{os.getpid()}"))
    r.add_argument("rest", nargs=argparse.REMAINDER)

    args = ap.parse_args()
    if args.cmd in ("status", "health"):
        code, data = uds_http(args.socket, "GET", f"/v1/{args.cmd}")
        print(json.dumps(data, indent=2) if isinstance(data, dict) else data)
        sys.exit(0 if code == 200 else 1)
    if args.cmd == "unquarantine":
        gpus = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus else None
        body = {"gpus": gpus} if gpus is not None else {}
        code, data = uds_http(args.socket, "POST", "/v1/unquarantine", body)
        print(json.dumps(data, indent=2) if isinstance(data, dict) else data)
        sys.exit(0 if code == 200 else 1)
    if args.cmd == "run":
        cmd = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
        if not cmd:
            sys.exit("gpu_claim run: provide a command after --")
        env = dict(os.environ, GPU_LEASE_SOCK=args.socket, GPU_CLAIM_OWNER=args.owner)
        acquire_py = HERE / "sdk" / "svc_gpu_acquire.py"
        rc = subprocess.call(
            [
                sys.executable,
                str(acquire_py),
                "--socket",
                args.socket,
                "--gpus",
                str(args.gpus),
                "--kind",
                "check" if args.kind == "eval" else args.kind,
                "--task",
                args.task,
                "--owner",
                args.owner,
                "--no-assert",
                "--",
                *cmd,
            ],
            env=env,
        )
        sys.exit(rc)


if __name__ == "__main__":
    main()
