"""Re-verify a saved submission: the agent puts a finished trial's /submission (and the packages the agent installed in
/opt/candidate-env) back exactly as they were saved and does nothing else, so the judge runs again on the agent's final
tree, switches and environment.

    python scripts/run_trials.py ... --trial llava:agents.replay:Replay \\
        -- --ak submission=/path/to/saved/<job>/artifacts/submission

For a trial whose agent finished but whose verification produced no verdict for a reason outside the candidate (for
example a timing run of the reference disturbed by other work on the host). `submission` is a copy of the trial's
`artifacts/submission` (the task directory, with its git history, and switches.json), readable on the host that runs
the trial. The candidate environment is taken from `candidate_env`, by default the trial's `artifacts/opt/candidate-env`
next to it (copy the whole `artifacts` directory); trials saved before the tasks listed it as an artifact have none,
and the image's own (empty) candidate environment is used, as the metadata records. This is not an agent run: results
are recorded under the agent name `replay`.
"""
import json
from pathlib import Path, PurePosixPath
import shlex
from typing import override

from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field

from .rba_agent import RESTORE_PYTHON, RESTORE_SCRIPT

AGENT_USER = "agent"

CANDIDATE_ENV = PurePosixPath("/opt/candidate-env")


class ReplayOptions(AgentOptions):
    submission: str = Field(description="host path of a saved artifacts/submission directory (required)")
    candidate_env: str | None = Field(
        default=None, description="host path of the saved candidate environment; default <submission>/../opt/"
                                  "candidate-env when it exists, else the image's own")


def saved_candidate_env(submission: Path, option: str | None) -> Path | None:
    if option:
        path = Path(option)
        if not (path / "bin").is_dir():
            raise ValueError(f"{path} is not a saved candidate environment (no bin/)")
        return path
    path = submission.parent / "opt" / CANDIDATE_ENV.name
    return path if (path / "bin").is_dir() else None


class Replay(BaseAgent):
    options_model = ReplayOptions
    options: ReplayOptions

    @staticmethod
    @override
    def name() -> str:
        return "replay"

    @override
    def version(self) -> str:
        return "1.0.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    @override
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        source = Path(self.options.submission)
        workdir = PurePosixPath(getattr(getattr(environment, "task_env_config", None), "workdir", None)
                                or "/submission")
        task_dir = workdir.name
        repos = ("slime", "sglang", "Megatron-LM") if task_dir in ("slime_grpo", "slime_opd") else (".",)
        if workdir.parent != PurePosixPath("/submission") or not all(
                (source / task_dir / repo / ".git").is_dir() for repo in repos) \
                or not (source / "switches.json").is_file():
            raise ValueError(f"{source} is not a saved submission for {workdir}: expected {task_dir}/ (with .git) "
                             "and switches.json")
        candidate_env = saved_candidate_env(source, self.options.candidate_env)
        target = shlex.quote(str(workdir))
        # Empty the task directory in place (the directory itself stays), then copy the saved one over it.
        cleared = await environment.exec(f"find {target} -mindepth 1 -maxdepth 1 -exec rm -rf {{}} +", user="root")
        if cleared.return_code:
            raise RuntimeError(f"clearing the original checkout failed: {cleared.stderr}")
        await environment.upload_dir(source / task_dir, str(workdir))
        await environment.upload_file(source / "switches.json", "/submission/switches.json")
        owners = "/submission"
        if candidate_env is not None:              # the same for the agent's installed packages
            # Preserve the image's interpreter links if Harbor omitted them on download.
            stage = await environment.exec("mktemp -d /var/tmp/replay.XXXXXXXX", user="root")
            if stage.return_code:
                raise RuntimeError("cannot stage the saved candidate environment")
            staged = stage.stdout.strip() + "/candidate-env"
            await environment.upload_dir(candidate_env, staged)
            items = [{"staged": staged, "target": str(CANDIDATE_ENV), "type": "directory"}]
            restored = await environment.exec(
                f'{RESTORE_PYTHON}"$PY" -I -c {shlex.quote(RESTORE_SCRIPT)} {shlex.quote(json.dumps(items))} '
                f'&& rm -rf {shlex.quote(stage.stdout.strip())}',
                user="root")
            if restored.return_code:
                raise RuntimeError(f"candidate environment restore failed: {restored.stderr}")
            owners += f" {CANDIDATE_ENV}"
        owned = await environment.exec(f"chown -R {AGENT_USER}:{AGENT_USER} {owners}", user="root")
        if owned.return_code != 0:
            raise RuntimeError(f"restoring the submission failed: {owned.stderr or owned.stdout}")
        # As the agent user, who owns the repository now (git refuses a repository owned by another user).
        commands = [f"git -C {target}/{repo} log --oneline -1 && git -C {target}/{repo} status --short | head -5"
                    for repo in repos]
        result = await environment.exec(" && ".join(commands), user=AGENT_USER)
        if result.return_code != 0:
            raise RuntimeError(f"the restored submission is not a readable git repository: {result.stderr or result.stdout}")
        context.metadata = {**(context.metadata or {}), "replay": {
            "submission": str(source), "head": (result.stdout or "").strip().splitlines()[:1],
            "candidate_env": str(candidate_env) if candidate_env is not None else None}}
