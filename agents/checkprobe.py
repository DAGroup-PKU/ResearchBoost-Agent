"""Test-only agent: run a shell script of the host inside the task container as the agent user, nothing else.

    python scripts/run_trials.py ... --full --trial llava:agents.checkprobe:CheckProbe \\
        -- --ak script=/path/to/probe.sh

Used to time the judge's check modes (check, check --skip-timing, check --n1) on a known candidate and to confirm
that `check --final` is refused to the agent. The script's output is saved as <agent logs>/checkprobe.log and its
last line, if it is JSON, as the trial's metadata. Results are recorded under the agent name `checkprobe`; this is
not an agent run.
"""
import json
from pathlib import Path
from typing import override

from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field

AGENT_USER = "agent"
TARGET = "/tmp/checkprobe.sh"


class CheckProbeOptions(AgentOptions):
    script: str = Field(description="host path of the shell script to run as the agent user (required)")
    timeout_min: int = Field(default=240, description="limit for the script")


class CheckProbe(BaseAgent):
    options_model = CheckProbeOptions
    options: CheckProbeOptions

    @staticmethod
    @override
    def name() -> str:
        return "checkprobe"

    @override
    def version(self) -> str:
        return "1.0.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    @override
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        script = Path(self.options.script)
        await environment.upload_file(script, TARGET)
        await environment.exec(f"chown {AGENT_USER}: {TARGET} && chmod 0755 {TARGET}", user="root")
        result = await environment.exec(f"bash {TARGET} 2>&1", user=AGENT_USER,
                                        timeout_sec=self.options.timeout_min * 60)
        out = result.stdout or ""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "checkprobe.log").write_text(out + f"\n[exit {result.return_code}]\n")
        last = out.strip().splitlines()[-1] if out.strip() else ""
        try:
            summary = json.loads(last)
        except ValueError:
            summary = {"last_line": last[-500:]}
        context.metadata = {**(context.metadata or {}), "checkprobe": summary, "exit": result.return_code}
