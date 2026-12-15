"""Request a tool-free Gemini Neon proposal using only the public RBA context."""
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from urllib.parse import urlsplit

MODEL = os.environ.get("NEON_MODEL", "gemini-2.5-pro")
AGY_MODEL = os.environ.get("NEON_CLI_MODEL", MODEL)
SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {"hypothesis": {"type": "string"}, "source": {"type": "string"}},
        "required": ["hypothesis", "source"],
        "additionalProperties": False,
    },
    separators=(",", ":"),
)


def _propose_agy(task, source, feedback, *, timeout, agy=None):
    deadline = time.monotonic() + timeout
    agy = agy or os.environ.get("NEON_AGY_BIN") or os.environ.get("AGENT_CLI", "agy")
    agy_bin = shutil.which(agy) or agy
    if not os.access(agy_bin, os.X_OK):
        raise RuntimeError(f"Local agent CLI launcher is unavailable: {agy}")
    payload = json.dumps(
        dict(task=task, current_source=source, observations=feedback),
        ensure_ascii=False,
        allow_nan=False,
    )
    prompt = (
        "Optimize the supplied workload within its public contract. "
        "Do NOT call any tools, read local files, or run commands; rely strictly on the supplied JSON context. "
        "Return a JSON object with two strings: hypothesis (a testable explanation) and source (the complete "
        "replacement or inspection JSON in the language of the supplied source).\n\n"
        + payload
    )
    use_stream_json = len(prompt.encode("utf-8")) >= 131_072
    stream_payload = (
        json.dumps(
            {"event": "user", "message": {"role": "user", "content": prompt}},
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
        if use_stream_json
        else None
    )
    max_attempts = 5
    for attempt in range(max_attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Neon proposal budget exhausted")
        with tempfile.TemporaryDirectory() as tmp:
            if use_stream_json:
                args = [
                    agy_bin,
                    "--model",
                    AGY_MODEL,
                    "--disable-slash-commands",
                    "--sandbox",
                    "--input-format",
                    "stream-json",
                    "--output-format",
                    "stream-json",
                    "--json-schema",
                    SCHEMA,
                ]
            else:
                args = [
                    agy_bin,
                    "--model",
                    AGY_MODEL,
                    "--disable-slash-commands",
                    "--sandbox",
                    "--output-format",
                    "json",
                    "--json-schema",
                    SCHEMA,
                    f"--print={prompt}",
                ]
            env = os.environ.copy()
            env["AGENT_CLI_TIMEOUT"] = str(max(60, int(remaining)))
            try:
                proc = subprocess.run(
                    args,
                    cwd=tmp,
                    env=env,
                    input=stream_payload,
                    capture_output=True,
                    text=True,
                    timeout=max(1.0, remaining),
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("Neon proposal budget exhausted") from exc
        if proc.returncode != 0:
            if attempt == max_attempts - 1:
                raise RuntimeError(f"{agy} exited {proc.returncode}: {proc.stderr[:300]}")
            time.sleep(min(15, 2 ** attempt, max(0, deadline - time.monotonic())))
            continue
        try:
            if use_stream_json:
                record = None
                for raw_line in reversed(proc.stdout.splitlines()):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(item, dict) and item.get("event") == "result" and isinstance(item.get("result"), dict):
                        record = item["result"]
                        break
                if record is None:
                    raise ValueError("missing stream-json result event")
            else:
                record = json.loads(proc.stdout)
        except ValueError as exc:
            if attempt == max_attempts - 1:
                raise RuntimeError(f"{agy} non-JSON output: {proc.stdout[:300]}") from exc
            time.sleep(min(15, 2 ** attempt, max(0, deadline - time.monotonic())))
            continue
        if record.get("status") != "SUCCESS":
            if attempt == max_attempts - 1:
                raise RuntimeError(f"{agy} did not succeed: {record.get('status')} {record.get('error')}")
            time.sleep(min(15, 2 ** attempt, max(0, deadline - time.monotonic())))
            continue
        result = record.get("structured_output")
        if not isinstance(result, dict):
            text = (record.get("response") or "").strip()
            if text.startswith("```"):
                lines = text.splitlines()
                if len(lines) >= 2 and lines[-1].strip() == "```":
                    text = "\n".join(lines[1:-1]).strip()
            result = json.loads(text)
        if (
            isinstance(result, dict)
            and set(result) == {"source", "hypothesis"}
            and all(isinstance(x, str) and x.strip() for x in result.values())
        ):
            return result
        if attempt == max_attempts - 1:
            raise ValueError("Invalid Neon proposal")
        time.sleep(min(15, 2 ** attempt, max(0, deadline - time.monotonic())))
    raise RuntimeError("Neon proposal failed after retries")


def propose(task, source, feedback, *, timeout=240):
    if not os.environ.get("NEON_BASE_URL"):
        return _propose_agy(task, source, feedback, timeout=timeout)
    endpoint = urlsplit(os.environ["NEON_BASE_URL"])
    if endpoint.scheme != "https" or not endpoint.hostname or endpoint.username or endpoint.query or endpoint.fragment:
        raise ValueError("Expected a trusted HTTPS Neon endpoint")
    request = dict(model=MODEL, max_tokens=8192,
                   system="Optimize the supplied workload. Return only JSON with two strings, hypothesis and source.",
                   messages=[dict(role="user", content=json.dumps(dict(
                       task=task, current_source=source, observations=feedback), ensure_ascii=False, allow_nan=False))])
    headers = {"Authorization": "Bearer " + os.environ["NEON_AUTH_TOKEN"],
               "x-api-key": os.environ["NEON_AUTH_TOKEN"], "Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    deadline = time.monotonic() + timeout
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Neon proposal budget exhausted")
        client = http.client.HTTPSConnection(endpoint.hostname, endpoint.port, timeout=remaining)
        try:
            client.request("POST", endpoint.path.rstrip("/") + "/v1/messages",
                           json.dumps(request).encode(), headers)
            response = client.getresponse()
            status = response.status
            body = response.read()
        finally:
            client.close()
        if status == 200:
            break
        if attempt == 2 or status not in {408, 429, 500, 502, 503, 504, 529}:
            raise RuntimeError(f"Neon provider HTTP {status}")
        time.sleep(min(2 ** attempt, max(0, deadline - time.monotonic())))
    record = json.loads(body)
    if record.get("model") != MODEL or record.get("stop_reason") != "end_turn":
        raise RuntimeError("Provider did not confirm a completed Neon response")
    output = "".join(part["text"] for part in record["content"] if part.get("type") == "text").strip()
    if output.startswith("```json\n") and output.endswith("\n```"):
        output = output[8:-4]
    result = json.loads(output)
    if not isinstance(result, dict) or set(result) != {"source", "hypothesis"} or not all(
            isinstance(x, str) and x.strip() for x in result.values()):
        raise ValueError("Invalid Neon proposal")
    return result
