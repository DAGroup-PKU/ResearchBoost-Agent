"""Run candidate code in a disposable CPU container with a JSON-only interface.

Only the explicitly supplied public source and request enter the container.
The trusted parent owns inputs, score calculation and validation. In particular,
no timing or correctness claim printed by the candidate is authoritative.
"""
import json
import os
import subprocess
import threading
import uuid


class CandidateError(RuntimeError):
    pass


def run_candidate(image, source, request, *, timeout=20, max_output=1 << 20, compile_cpp=False):
    if not image.startswith("sha256:") or len(image) != 71:
        raise ValueError("A pinned local image ID is required")
    envelope = {"source": source.decode("utf-8"), "request": request}
    payload = json.dumps(envelope, allow_nan=False).encode() + b"\n"
    name = "tl-eval-" + uuid.uuid4().hex
    boot = (
        "import io,json,sys; data=json.load(sys.stdin); "
        "sys.stdin=io.StringIO(json.dumps(data['request'])+'\\n'); "
        "exec(compile(data['source'],'candidate.py','exec'),"
        "{'__name__':'__main__','__file__':'candidate.py'})"
    )
    args = [
        "docker", "run", "--name", name, "--pull=never", "--rm", "-i",
        "--network=none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--pids-limit=64",
        "--cpus=1", "--memory=512m", "--memory-swap=512m",
        "--user=65534:65534", "--tmpfs=/tmp:rw,nosuid,nodev,size=32m",
        *(["--tmpfs=/build:rw,exec,nosuid,nodev,size=32m,mode=1777", "--workdir=/build"]
          if compile_cpp else ["--workdir=/tmp"]),
        "--entrypoint=python", image,
        "-I", "-B", "-u", "-c", boot,
    ]
    # Bound the returned bytes while reading. Do not buffer arbitrary stderr.
    output = bytearray()
    overflow = threading.Event()
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as proc:
        def read():
            while data := os.read(proc.stdout.fileno(), 8192):
                if len(output) + len(data) > max_output:
                    overflow.set()
                    proc.kill()
                    break
                output.extend(data)

        def write():
            try:
                proc.stdin.write(payload)
                proc.stdin.close()
            except BrokenPipeError:
                pass

        reader = threading.Thread(target=read)
        writer = threading.Thread(target=write)
        reader.start()
        writer.start()
        try:
            status = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            raise CandidateError("Candidate exceeded wall-time budget") from exc
        finally:
            if proc.poll() is None:
                proc.kill()
            subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10)
            reader.join()
            writer.join()
    if overflow.is_set() or status:
        raise CandidateError("Invalid or oversized candidate response")
    try:
        return json.loads(output)
    except (ValueError, UnicodeError) as exc:
        raise CandidateError("Expected one JSON response") from exc
