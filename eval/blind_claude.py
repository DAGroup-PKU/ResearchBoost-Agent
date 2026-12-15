"""Claude Code proposal adapter for the public RBA loop, via the local cc-gpt relay."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

MODEL = "gpt-6.3-astra"


def propose(task, source, feedback, *, timeout=240, relay=None, claude=None):
    deadline = time.monotonic() + timeout
    claude = claude or shutil.which("claude")
    relay = relay or os.environ.get("CLAUDE_RELAY_BIN") or shutil.which("cc-gpt") or "cc-gpt"
    if not claude or not os.access(relay, os.X_OK):
        raise RuntimeError("Claude Code or its local GPT relay is unavailable")
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "config"
        config.mkdir()
        # cc-gpt supplies the transport credentials directly to the trusted launcher.
        result = subprocess.run([relay, "env", "--config-dir", str(config)], capture_output=True,
                                text=True, check=True, timeout=min(5, timeout))
        transport = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        if transport.get("ANTHROPIC_MODEL") != MODEL:
            raise ValueError("Local relay is configured for a different model")
        env = {"PATH": os.defpath, "HOME": tmp, "TMPDIR": tmp, "CLAUDE_CONFIG_DIR": str(config),
               "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
        for key in ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY",
                    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy",
                    "no_proxy", "NODE_EXTRA_CA_CERTS"):
            if key in transport:
                env[key] = transport[key]
        prompt = json.dumps(dict(task=task, current_source=source, observations=feedback),
                            allow_nan=False, ensure_ascii=False)
        args = [claude, "--print", "--bare", "--tools", "", "--disable-slash-commands",
                "--no-session-persistence", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                "--setting-sources", "", "--permission-mode", "dontAsk", "--model", MODEL,
                "--output-format", "json", "--system-prompt",
                "Optimize the supplied workload within its public contract. Return a JSON object with "
                "two strings: hypothesis, a testable explanation, and source, the complete replacement "
                "in the language of the supplied source."]
        result = subprocess.run(args, cwd=tmp, input=prompt, env=env, capture_output=True, text=True,
                                timeout=max(0, deadline - time.monotonic()), check=False)
        if result.returncode:
            raise RuntimeError(f"Claude Code exited {result.returncode}")
        response = json.loads(result.stdout)
        if response.get("is_error") or set(response.get("modelUsage", {})) != {MODEL}:
            raise RuntimeError("Response did not confirm the requested model")
        text = response["result"].strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2 and lines[-1].strip() == "```":
                text = "\n".join(lines[1:-1]).strip()
        proposal = json.loads(text)
        if (not isinstance(proposal, dict) or set(proposal) != {"hypothesis", "source"} or
                not all(isinstance(v, str) and v.strip() for v in proposal.values())):
            raise ValueError("Expected a hypothesis and complete replacement source")
        return proposal
