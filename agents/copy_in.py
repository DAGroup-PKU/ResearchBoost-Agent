"""Re-judge helper, not an agent run: copy an archived candidate into the container where the agent's own work would be.

A Compose overlay mounts the archive read-only at /rejudge: <task>/ (the final /submission/<task> of the original run),
switches.json and, for tasks that let the candidate install packages, candidate-env/ (the run's /opt/candidate-env).
The task's preparation has already run on the pristine tree (its controls need the unchanged tree there); this "agent"
then replaces /submission/<task>, /submission/switches.json and /opt/candidate-env with the archived ones, keeping the
owners the image gave them, and stops. The verifier judges the copied candidate exactly as at the end of the run.

    python scripts/run_trials.py ... --full --harness none --trial yoco:agents.copy_in:CopyIn \\
        --extra-docker-compose <overlay mounting the archive at /rejudge>

Results are recorded under the agent name `copyin`.
"""
import json
from typing import override

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

TARGET = "/tmp/copy_in.sh"
SCRIPT = r"""#!/bin/bash
set -euo pipefail
src=/rejudge
[ -d "$src" ] || { echo '{"error": "no archive mounted at /rejudge"}'; exit 1; }
task=""
for d in "$src"/*/; do n=$(basename "$d"); [ "$n" = candidate-env ] && continue; task=$n; done
[ -n "$task" ] && [ -d "/submission/$task" ] || { echo "{\"error\": \"no task tree for '$task'\"}"; exit 1; }
own=$(stat -c %u:%g "/submission/$task")
find "/submission/$task" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
cp -a "$src/$task/." "/submission/$task/"
chown -R "$own" "/submission/$task"
sw=absent
if [ -f "$src/switches.json" ]; then
  sown=$own; [ -e /submission/switches.json ] && sown=$(stat -c %u:%g /submission/switches.json)
  cp "$src/switches.json" /submission/switches.json; chown "$sown" /submission/switches.json; sw=copied
fi
env=absent
if [ -d "$src/candidate-env" ]; then
  eown=$(stat -c %u:%g /opt/candidate-env)
  find /opt/candidate-env -mindepth 1 -maxdepth 1 -exec rm -rf {} +
  cp -a "$src/candidate-env/." /opt/candidate-env/
  chown -R "$eown" /opt/candidate-env; env=copied
fi
files=$(find "/submission/$task" -type f | wc -l)
digest=$(cd "/submission/$task" && find . -type f -not -path '*/.git/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)
echo "{\"task\": \"$task\", \"files\": $files, \"tree_sha\": \"$digest\", \"owner\": \"$own\", \"switches\": \"$sw\", \"candidate_env\": \"$env\"}"
"""


class CopyIn(BaseAgent):
    @staticmethod
    @override
    def name() -> str:
        return "copyin"

    @override
    def version(self) -> str:
        return "1.0.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    @override
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        local = self.logs_dir / "copy_in.sh"
        local.write_text(SCRIPT)
        await environment.upload_file(local, TARGET)
        result = await environment.exec(f"bash {TARGET} 2>&1", user="root", timeout_sec=3600)
        out = result.stdout or ""
        (self.logs_dir / "copy_in.log").write_text(out + f"\n[exit {result.return_code}]\n")
        last = out.strip().splitlines()[-1] if out.strip() else ""
        try:
            summary = json.loads(last)
        except ValueError:
            summary = {"last_line": last[-500:]}
        context.metadata = {**(context.metadata or {}), "copy_in": summary, "exit": result.return_code}
        if result.return_code != 0:
            raise RuntimeError("copy-in failed: %s" % last[-300:])
