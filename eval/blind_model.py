"""Request one candidate revision using explicit public context and feedback."""
import json
import os
from pathlib import Path
import subprocess
import tempfile


def propose(public_task, baseline, feedback, model="gpt-6.3-astra", timeout=240):
    schema = {
        "type": "object", "additionalProperties": False,
        "required": ["hypothesis", "source"],
        "properties": {key: {"type": "string"} for key in ("hypothesis", "source")},
    }
    prompt = (
        "Optimize the supplied workload within its public contract. "
        "Return the entire replacement Python source and a short, testable hypothesis. "
        "Use only the supplied information. A separate evaluator runs your code.\n" +
        json.dumps({"task": public_task, "current_source": baseline, "history": feedback})
    )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        spec = root / "format.json"
        spec.write_text(json.dumps(schema))
        args = ["codex", "exec", "--ephemeral", "--skip-git-repo-check",
                "--ignore-user-config", "--ignore-rules", "--sandbox", "read-only",
                "--json", "--model", model, "--output-schema", str(spec)]
        for feature in ("shell_tool", "unified_exec", "apps", "plugins", "hooks",
                        "computer_use", "multi_agent", "memories", "shell_snapshot"):
            args.extend(["--disable", feature])
        args.extend(["-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0", "-"])
        proc = subprocess.run(args, cwd=root, input=prompt, text=True, capture_output=True,
                              timeout=timeout, env={k: v for k, v in os.environ.items()
                                                    if k not in {"PWD", "OLDPWD"}})
        if proc.returncode:
            raise RuntimeError(f"Model subprocess exited {proc.returncode}")
        last = None
        for line in proc.stdout.splitlines():
            event = json.loads(line)
            item = event.get("item", {})
            if item.get("type") == "error" and str(item.get("message", "")).startswith("Reconnecting..."):
                continue
            if item and item.get("type") not in {"reasoning", "agent_message"}:
                raise RuntimeError(f"Excluded model event type: {item.get('type')!r}")
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                last = item["text"]
        if last is None:
            raise RuntimeError("Missing final model response")
        proposal = json.loads(last)
        if set(proposal) != {"hypothesis", "source"} or not all(
                isinstance(v, str) for v in proposal.values()):
            raise ValueError("Invalid candidate proposal")
        return proposal
