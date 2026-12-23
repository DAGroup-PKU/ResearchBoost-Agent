"""Harbor's claude-code agent, installed from the npm registry instead of Claude's download host.

Harbor 0.24's claude-code installs Claude Code with the native installer from downloads.claude.ai (npm only on
Alpine). Some hosts reach nodejs.org and registry.npmjs.org but not that host; the npm package ships the same
native binary as an optional platform package. This agent is Harbor's claude-code with only the install step
changed: the official Node.js build (checksum-verified) in the agent user's home, then
`npm install -g --prefix ~/.local @anthropic-ai/claude-code[@version]`, so `claude` lands in ~/.local/bin, where
Harbor's claude-code looks for it. Running, options (`--ak version=...`), credentials and logs are Harbor's, with
the bench's harness of agents/claude_code_rba.py (`--ak harness=rba|none`, default rba).

    PYTHONPATH=. harbor run -p tasks -i llava --env-file researchboost.env \\
        -a agents.claude_code_npm:ClaudeCodeNpm -m anthropic/claude-opus-5-5 -n 1
"""
import re
import shlex
from typing import override

from harbor.environments.base import BaseEnvironment

from . import dsh_cli
from .claude_code_rba import ClaudeCodeRBA

PACKAGE = "@anthropic-ai/claude-code"
NODE_HOME = "$HOME/.local/share/harbor-claude-code/node"
_VERSION = re.compile(r"^[0-9A-Za-z][0-9A-Za-z.+_-]*$")  # an npm version or dist-tag


def install_script(version: str | None = None, node_version: str = dsh_cli.DEFAULT_NODE_VERSION) -> str:
    """Shell script, run as the agent user: Node.js (unless that version is already there), then Claude Code from
    npm into ~/.local; prints `claude --version` last."""
    if version is not None and not _VERSION.match(version):
        raise ValueError(f"invalid Claude Code version {version!r}: expected an npm version or dist-tag")
    node = dsh_cli.check_node_version(node_version)
    package = shlex.quote(f"{PACKAGE}@{version}" if version else PACKAGE)
    return "\n".join([
        "set -euo pipefail",
        f'node_home="{NODE_HOME}"',
        f"node_version={node}",
        'case "$(uname -m)" in x86_64|amd64) arch=x64 ;; aarch64|arm64) arch=arm64 ;;'
        ' *) echo "claude-code (npm): unsupported CPU $(uname -m)" >&2; exit 1 ;; esac',
        'if [ "$("$node_home/bin/node" --version 2>/dev/null || true)" != "$node_version" ]; then',
        '  tmp=$(mktemp -d)',
        '  tarball="node-$node_version-linux-$arch.tar.gz"',
        f'  node_dist="${{RBB_NODE_DIST_URL:-{dsh_cli.NODE_DIST_URL}}}"',
        '  curl -fsSL --retry 5 -o "$tmp/$tarball" "$node_dist/$node_version/$tarball"',
        '  curl -fsSL --retry 5 -o "$tmp/SHASUMS256.txt" "$node_dist/$node_version/SHASUMS256.txt"',
        """  (cd "$tmp" && awk -v name="$tarball" '$2 == name' SHASUMS256.txt | sha256sum -c -)""",
        '  rm -rf "$node_home" && mkdir -p "$node_home"',
        '  tar -xzf "$tmp/$tarball" -C "$node_home" --strip-components=1',
        '  rm -rf "$tmp"',
        "fi",
        'export PATH="$node_home/bin:$PATH"',
        f'npm install -g --prefix "$HOME/.local" --registry "${{RBB_NPM_REGISTRY:-https://registry.npmjs.org}}" --no-fund --no-audit --no-update-notifier --loglevel=error {package}',
        'export PATH="$HOME/.local/bin:$PATH"',
        "claude --version",
    ])


class ClaudeCodeNpm(ClaudeCodeRBA):
    @override
    async def install(self, environment: BaseEnvironment) -> None:
        chk = getattr(self, "_installed_claude_satisfies_version", None)
        if callable(chk) and await chk(environment):
            return
        await self.ensure_system_dependencies(environment, ("curl", "tar", "coreutils"))
        await self.exec_as_agent(environment, command=install_script(self._version))
