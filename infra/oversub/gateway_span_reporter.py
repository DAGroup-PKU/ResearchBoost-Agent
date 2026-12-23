#!/usr/bin/env python3
"""
Host Model-Gateway Active-Span Reporter (`gateway_span_reporter.py`) for Bench-Service v2.

Tracks in-flight LLM API requests per container owner from FIRST request byte to LAST response byte
(including streaming SSE/chunked responses) and reports `L(u, t)` to `lease_broker_v2.py` via BOTH:
  1. Direct UDS HTTP push (`POST /v1/gateway/span` delta=+1 on request start, delta=-1 on completion)
  2. Atomic JSON state file (`--state-file`, refreshed every 1s with `updated_at` heartbeat so the
     broker's fail-closed staleness guard stays green) + `GET /_oversub/active` inspection endpoint.

Owner resolution order for each proxied request:
  1. Explicit `X-RBB-Owner` HTTP header
  2. Registered container IP -> owner map (`POST /_oversub/register`)
  3. Docker bridge peer IP lookup (`docker inspect` cache)
"""
from __future__ import annotations

import argparse
import collections
import http.client
import http.server
import json
import os
import signal
import socket
import socketserver
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlparse


class SpanTracker:
    def __init__(self, state_file: Path | None = None, broker_sock: str | None = None):
        self.state_file = Path(state_file) if state_file else None
        self.broker_sock = broker_sock
        self.lock = threading.RLock()
        self.active_counts: dict[str, int] = collections.defaultdict(int)
        self.ip_to_owner: dict[str, str] = {}
        self.total_spans: int = 0
        self.stop_ev = threading.Event()
        if self.state_file:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self._write_state_locked()

    def register_ip(self, ip: str, owner: str):
        with self.lock:
            self.ip_to_owner[ip] = owner

    def resolve_owner(self, client_ip: str, header_owner: str = "") -> str:
        if header_owner:
            return header_owner.strip()
        with self.lock:
            if client_ip in self.ip_to_owner:
                return self.ip_to_owner[client_ip]
        # Best-effort Docker bridge IP -> container ID lookup
        try:
            r = subprocess.run(
                ["docker", "ps", "-q"], capture_output=True, text=True, timeout=3
            )
            cids = [c.strip() for c in r.stdout.splitlines() if c.strip()]
            if cids:
                r2 = subprocess.run(
                    [
                        "docker", "inspect", "-f",
                        "{{.Id}}\t{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}\t{{range .Config.Env}}{{println .}}{{end}}",
                    ] + cids,
                    capture_output=True, text=True, timeout=3,
                )
                for chunk in r2.stdout.split("\n"):
                    if "\t" in chunk:
                        parts = chunk.split("\t")
                        cid_full, ips = parts[0].strip(), parts[1].split()
                        if client_ip in ips:
                            env_owner = ""
                            for env_ln in parts[2:]:
                                for line in env_ln.splitlines():
                                    if line.startswith("GPU_CLAIM_OWNER=") and line.split("=", 1)[1].strip():
                                        env_owner = line.split("=", 1)[1].strip()
                                        break
                            ow = env_owner or f"cid:{cid_full[:12]}"
                            self.register_ip(client_ip, ow)
                            return ow
        except Exception:
            pass
        return f"ip:{client_ip}"

    def _push_broker(self, owner: str, delta: int):
        if not self.broker_sock or not os.path.exists(self.broker_sock):
            return
        try:
            conn = http.client.HTTPConnection("localhost", timeout=2.0)
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(2.0)
            s.connect(self.broker_sock)
            conn.sock = s
            try:
                body = json.dumps({"owner": owner, "delta": delta}).encode("utf-8")
                conn.request("POST", "/v1/gateway/span", body=body, headers={"Content-Type": "application/json"})
                conn.getresponse().read()
            finally:
                conn.close()
        except Exception:
            pass

    def _write_state_locked(self):
        if not self.state_file:
            return
        active = {k: v for k, v in self.active_counts.items() if v > 0}
        payload = {
            "updated_at": round(time.time(), 3),
            "active_counts": active,
            "active_owners": sorted(active.keys()),
            "total_spans": self.total_spans,
        }
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
        os.replace(tmp, self.state_file)

    def span_enter(self, owner: str):
        with self.lock:
            self.active_counts[owner] += 1
            self.total_spans += 1
            self._write_state_locked()
        self._push_broker(owner, +1)

    def span_exit(self, owner: str):
        with self.lock:
            self.active_counts[owner] = max(0, self.active_counts[owner] - 1)
            self._write_state_locked()
        self._push_broker(owner, -1)

    def snapshot(self) -> dict:
        with self.lock:
            active = {k: v for k, v in self.active_counts.items() if v > 0}
            return {
                "updated_at": round(time.time(), 3),
                "active_counts": active,
                "active_owners": sorted(active.keys()),
                "total_spans": self.total_spans,
            }

    def heartbeat_loop(self):
        while not self.stop_ev.is_set():
            with self.lock:
                self._write_state_locked()
            self.stop_ev.wait(timeout=1.0)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_proxy_handler(tracker: SpanTracker, upstream_url: str):
    up = urlparse(upstream_url)
    up_host = up.hostname or "127.0.0.1"
    up_port = up.port or (443 if up.scheme == "https" else 80)
    up_https = up.scheme == "https"

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _proxy(self):
            if self.path == "/_oversub/active" and self.command == "GET":
                return self._send_json(200, tracker.snapshot())
            if self.path == "/_oversub/register" and self.command == "POST":
                clen = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen else {}
                tracker.register_ip(str(body.get("ip", "")), str(body.get("owner", "")))
                return self._send_json(200, {"ok": True})

            owner = tracker.resolve_owner(self.client_address[0], self.headers.get("X-RBB-Owner", ""))
            tracker.span_enter(owner)
            try:
                clen = int(self.headers.get("Content-Length", "0") or "0")
                req_body = self.rfile.read(clen) if clen > 0 else None
                fwd_hdrs = {
                    k: v for k, v in self.headers.items()
                    if k.lower() not in ("host", "connection", "proxy-connection", "x-rbb-owner")
                }
                conn_cls = http.client.HTTPSConnection if up_https else http.client.HTTPConnection
                conn = conn_cls(up_host, up_port, timeout=1800.0)
                try:
                    conn.request(self.command, self.path, body=req_body, headers=fwd_hdrs)
                    resp = conn.getresponse()
                    is_chunked = (resp.getheader("Transfer-Encoding") or "").lower() == "chunked"
                    content_type = (resp.getheader("Content-Type") or "").lower()
                    is_sse = "text/event-stream" in content_type
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        if k.lower() in ("transfer-encoding", "connection", "content-length"):
                            continue
                        self.send_header(k, v)
                    if is_chunked or is_sse:
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = resp.read(16384)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    else:
                        data = resp.read()
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        if data:
                            self.wfile.write(data)
                finally:
                    conn.close()
            except Exception as exc:
                self._send_json(502, {"error": str(exc)})
            finally:
                tracker.span_exit(owner)

        do_GET = _proxy
        do_POST = _proxy
        do_PUT = _proxy
        do_DELETE = _proxy

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Bench-Service v2 Host Model-Gateway Active-Span Reporter")
    ap.add_argument("--listen", default="127.0.0.1:18970", help="host:port to listen on")
    ap.add_argument("--upstream", required=True, help="Upstream model gateway URL, e.g. http://127.0.0.1:18909")
    ap.add_argument("--state-file", default="/run/gpu-lease/gateway_spans.json")
    ap.add_argument("--broker-sock", default=None, help="Optional lease_broker_v2 UDS for push updates")
    a = ap.parse_args()

    host, port_s = a.listen.rsplit(":", 1)
    tracker = SpanTracker(state_file=Path(a.state_file) if a.state_file else None, broker_sock=a.broker_sock)
    t_hb = threading.Thread(target=tracker.heartbeat_loop, daemon=True)
    t_hb.start()

    srv = ThreadingHTTPServer((host, int(port_s)), make_proxy_handler(tracker, a.upstream))
    print(f"gateway_span_reporter listening on http://{a.listen} -> {a.upstream} state={a.state_file}", flush=True)

    def _sig(signum, frame):
        tracker.stop_ev.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    try:
        srv.serve_forever()
    finally:
        tracker.stop_ev.set()
        srv.server_close()


if __name__ == "__main__":
    main()
