"""Harbor's codex agent with the bench's harness (agents/codex_rba.py), installed via official Node.js + npm.

Harbor 0.24's built-in codex installs Node.js with nvm from raw.githubusercontent.com. On hosts that only reach
nodejs.org and registry.npmjs.org (or a mirror specified via RBB_NODE_DIST_URL / RBB_NPM_REGISTRY), CodexNpm installs
the checksum-verified Node.js binary into the agent user's home, installs `@openai/codex[@version]` via npm, and links
`node` and `codex` into /usr/local/bin. Running, options (`--ak version=...`, `--ak config=<config.toml>`),
credentials and logs are CodexRBA's.

    PYTHONPATH=. harbor run -p tasks -i llava --env-file researchboost.env \
        -a agents.codex_npm:CodexNpm -m openai/gpt-6-astra -n 1
"""
import re
import shlex
from typing import override

from harbor.environments.base import BaseEnvironment

from . import dsh_cli
from .codex_rba import CodexRBA

PACKAGE = "@openai/codex"
NODE_HOME = "$HOME/.local/share/harbor-codex/node"
_VERSION = re.compile(r"^[0-9A-Za-z][0-9A-Za-z.+_-]*$")


def install_script(version: str | None = None, node_version: str = dsh_cli.DEFAULT_NODE_VERSION) -> str:
    """Shell script, run as the agent user: Node.js (unless already present), then Codex from npm into ~/.local."""
    if version is not None and not _VERSION.match(version):
        raise ValueError(f"invalid Codex version {version!r}: expected an npm version or dist-tag")
    node = dsh_cli.check_node_version(node_version)
    package = shlex.quote(f"{PACKAGE}@{version}" if version else PACKAGE)
    return "\n".join([
        "set -euo pipefail",
        f'node_home="{NODE_HOME}"',
        f"node_version={node}",
        'case "$(uname -m)" in x86_64|amd64) arch=x64 ;; aarch64|arm64) arch=arm64 ;;'
        ' *) echo "codex (npm): unsupported CPU $(uname -m)" >&2; exit 1 ;; esac',
        'if [ "$("$node_home/bin/node" --version 2>/dev/null || true)" != "$node_version" ]; then',
        '  tmp=$(mktemp -d)',
        '  tarball="node-$node_version-linux-$arch.tar.gz"',
        f'  node_dist="${{RBB_NODE_DIST_URL:-{dsh_cli.NODE_DIST_URL}}}"',
        '  curl -fsSL --retry 5 --retry-all-errors -o "$tmp/$tarball" "$node_dist/$node_version/$tarball"',
        '  curl -fsSL --retry 5 --retry-all-errors -o "$tmp/SHASUMS256.txt" "$node_dist/$node_version/SHASUMS256.txt"',
        """  (cd "$tmp" && awk -v name="$tarball" '$2 == name' SHASUMS256.txt | sha256sum -c -)""",
        '  rm -rf "$node_home" && mkdir -p "$node_home"',
        '  tar -xzf "$tmp/$tarball" -C "$node_home" --strip-components=1',
        '  rm -rf "$tmp"',
        "fi",
        'export PATH="$node_home/bin:$PATH"',
        f'npm install -g --prefix "$HOME/.local" --registry "${{RBB_NPM_REGISTRY:-https://registry.npmjs.org}}" --no-fund --no-audit --no-update-notifier --loglevel=error {package}',
        'export PATH="$HOME/.local/bin:$PATH"',
        "codex --version",
    ])


def link_script() -> str:
    """Shell script, run as root with the agent's home in AGENT_HOME: node and codex into /usr/local/bin."""
    return "\n".join([
        "set -euo pipefail",
        f'node_home="{NODE_HOME.replace("$HOME", "$AGENT_HOME")}"',
        'ln -sf "$node_home/bin/node" /usr/local/bin/node',
        'ln -sf "$AGENT_HOME/.local/bin/codex" /usr/local/bin/codex',
    ])


class CodexNpm(CodexRBA):
    @override
    async def install(self, environment: BaseEnvironment) -> None:
        chk = getattr(self, "_installed_codex_satisfies_version", None)
        if callable(chk) and await chk(environment):
            return
        await self.ensure_system_dependencies(environment, ("curl", "tar", "coreutils", "ripgrep"))
        await self.exec_as_agent(environment, command=install_script(self._version))
        home = await self.exec_as_agent(environment, command='printf %s "$HOME"')
        await self.exec_as_root(environment, command=link_script(),
                                env={"AGENT_HOME": (home.stdout or "").strip()})
