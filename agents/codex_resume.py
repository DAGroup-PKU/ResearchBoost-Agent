"""Continue a finished CodexNpm trial with a longer total budget: the same Codex session on the saved submission.

A trial that ran with a shorter budget than intended (e.g. 5 of 10 hours) is continued in a new trial instead of
starting over: the agent puts the trial's saved /submission back (as agents/replay.py does), restores Codex's saved
session directory into its log directory, and every turn resumes that session (`codex exec resume --last`, Harbor's
own resume path). The first message states the total budget, the time already used and that the machine is new
(nothing outside /submission survives); later turns are the harness's fixed continuation message. The deadline is
this trial's agent timeout, which run_trials sets to the remaining budget (--agent-timeout-min).

    python scripts/run_trials.py ... --agent-timeout-min 320 \\
        --trial llava:agents.codex_resume:CodexResume:openai/<model> \\
        -- --ak submission=<job>/<trial>/artifacts/submission --ak sessions=<job>/<trial>/agent/sessions \\
           --ak used_min=280.4 --ak total_budget_min=600 --ak config=<config.toml>

The result is a continued run (recorded under its own agent name), not a single uninterrupted run of that budget.
"""
from pathlib import Path, PurePosixPath
import shlex
import time
from typing import override

from harbor.agents.installed.base import with_prompt_template
from harbor.agents.installed.codex import Codex
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field

from . import rba_harness
from .codex_npm import CodexNpm
from .codex_rba import CodexRBAOptions

AGENT_USER = "agent"


class CodexResumeOptions(CodexRBAOptions):
    submission: str = Field(description="host path of the earlier trial's artifacts/submission (required)")
    sessions: str = Field(description="host path of the earlier trial's agent/sessions (Codex's session directory)")
    used_min: float = Field(ge=0, description="minutes the earlier trial's agent ran")
    total_budget_min: float = Field(gt=0, description="the intended total agent budget in minutes")


def resume_message(used_min: float, total_min: float, minutes_left: int) -> str:
    """The first message of the continued session. It says nothing about the time (the agent is not told its time);
    the arguments are kept for the record and the callers."""
    return ("Your working time is not over: the run continues on a new machine: /submission (your commits, WORK_LOG.md and switches.json) is exactly as you "
            "left it, but everything else is gone (files under /tmp, built caches, your own scripts and measurement "
            "outputs), so re-create what you need. Your earlier final submission still counts as the starting point; "
            "keep /submission valid at all times. " + rba_harness.continuation_message())


class CodexResume(CodexNpm):
    options_model = CodexResumeOptions
    options: CodexResumeOptions

    @staticmethod
    @override
    def name() -> str:
        return "codex-resume"

    @override
    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        await self._restore_submission(environment)
        await self._restore_sessions(environment)
        await self._rba_start(environment, instruction)     # deadline, skill cards (the first prompt is not used)
        self._rba_streams_done = 0
        minutes = int(max(0, (self._rba_record.deadline or time.time()) - time.time()) // 60)
        first = resume_message(self.options.used_min, self.options.total_budget_min, minutes)

        async def run_turn(text: str, resume: bool) -> rba_harness.TurnOutcome:
            await self._keep_stream(environment)
            self._resume = True                         # every turn continues the restored session
            try:
                await Codex.run.__wrapped__(self, text, environment, context)
            except Exception as exc:
                exc.rba_outcome = self._turn_outcome()
                raise
            finally:
                self._resume = False
            return self._turn_outcome()

        await self._rba_drive(run_turn, first, environment,
                              can_resume=lambda: (self.logs_dir / "sessions").is_dir())

    @override
    def _rba_budget(self) -> str:
        return rba_harness.budget_label(self.options.total_budget_min * 60)

    async def _restore_submission(self, environment: BaseEnvironment) -> None:
        source = Path(self.options.submission)
        workdir = PurePosixPath(getattr(getattr(environment, "task_env_config", None), "workdir", None)
                                or "/submission")
        task_dir = workdir.name
        task_src = source / task_dir
        sub_git_repos = (
            [task_src] if (task_src / ".git").is_dir()
            else [p for p in sorted(task_src.iterdir()) if p.is_dir() and (p / ".git").is_dir()] if task_src.is_dir()
            else []
        )
        if workdir.parent != PurePosixPath("/submission") or not sub_git_repos \
                or not (source / "switches.json").is_file():
            raise ValueError(f"{source} is not a saved submission for {workdir}: expected {task_dir}/ (with .git) "
                             "and switches.json")
        target = shlex.quote(str(workdir))
        await self.exec_as_root(environment, command=f"find {target} -mindepth 1 -maxdepth 1 -exec rm -rf {{}} +")
        await environment.upload_dir(task_src, str(workdir))
        await environment.upload_file(source / "switches.json", "/submission/switches.json")
        if (source / "WORK_LOG.md").is_file():
            await environment.upload_file(source / "WORK_LOG.md", "/submission/WORK_LOG.md")
        await self.exec_as_root(environment, command=f"chown -R {AGENT_USER}:{AGENT_USER} /submission")
        for gr in sub_git_repos:
            rel_repo = workdir if gr == task_src else (workdir / gr.name)
            await self.exec_as_agent(environment, command=f"git -C {shlex.quote(str(rel_repo))} log --oneline -1")

    async def _restore_sessions(self, environment: BaseEnvironment) -> None:
        source = Path(self.options.sessions)
        if not any(source.rglob("rollout-*.jsonl")):
            raise ValueError(f"{source} holds no Codex session (rollout-*.jsonl)")
        target = (self.environment_logs_dir / "sessions").as_posix()
        await self.exec_as_root(environment, command=f"rm -rf {shlex.quote(target)}")
        await environment.upload_dir(source, target)
        await self.exec_as_root(environment, command=f"chown -R {AGENT_USER}:{AGENT_USER} {shlex.quote(target)}")
