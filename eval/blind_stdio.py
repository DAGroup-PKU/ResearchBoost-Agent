"""Keep heavy evaluations on the cluster and run the tool-less model over a trusted stdio channel."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from blind_claude import propose


def emit(stream, message):
    stream.write(json.dumps(message, allow_nan=False) + "\n")
    stream.flush()


def remote_proposal(task, source, feedback, *, timeout):
    emit(sys.stdout, dict(action="propose", task=task, source=source, feedback=feedback, timeout=timeout))
    line = sys.stdin.readline()
    if not line:
        raise EOFError("Model transport disconnected")
    reply = json.loads(line)
    if reply == {"timeout": True}:
        raise TimeoutError("Model proposal budget exhausted")
    if set(reply) != {"hypothesis", "source"} or not all(isinstance(v, str) for v in reply.values()):
        raise ValueError("Invalid model response")
    return reply


def serve(reader, writer, *, model=propose):
    for line in reader:
        request = json.loads(line)
        if set(request) == {"action"} and request["action"] == "complete":
            return
        if set(request) != {"action", "task", "source", "feedback", "timeout"} or request.pop("action") != "propose":
            raise ValueError("Unexpected coordinator message")
        try:
            answer = model(**request)
        except TimeoutError:
            emit(writer, {"timeout": True})
            continue
        emit(writer, answer)
    raise EOFError("Remote selection ended without completing")


def main():
    if sys.argv[1:2] == ["remote"]:
        from run_transfer_blind import main as run
        run(["select", *sys.argv[2:]], proposal=remote_proposal)
        emit(sys.stdout, dict(action="complete"))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, default=22)
    p.add_argument("--identity", type=Path)
    p.add_argument("--remote-script", required=True)
    p.add_argument("--remote-python", default="python3.12")
    p.add_argument("--proposal-model", choices=("astra", "neon"), default="astra")
    args, select_args = p.parse_known_args()
    model = propose
    if args.proposal_model == "neon":
        from blind_neon import propose as neon_propose
        model = neon_propose
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-p", str(args.port)]
    if args.identity:
        command += ["-i", str(args.identity)]
    command += ["--", args.host, shlex.join([args.remote_python, args.remote_script, "remote", *select_args])]
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        serve(child.stdout, child.stdin, model=model)
        child.stdin.close()
        if child.wait() != 0:
            raise RuntimeError("Remote selection failed")
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()


if __name__ == "__main__":
    main()
