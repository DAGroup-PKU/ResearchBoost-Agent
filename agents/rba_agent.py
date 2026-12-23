"""The Harbor side of the round-protocol harness (agents/rba_harness.py), shared by the agent wrappers of this bench
(agents/dsh.py, agents/claude_code_rba.py).

A wrapper mixes RBAOptions into its options model and RBAHarnessMixin into its class, then in run():

    prompt = await self._rba_start(environment, instruction)      # deadline, skills, addendum
    record = await rba_harness.drive(run_turn, first_prompt=prompt, record=self._rba_record,
                                     policy=self._rba_policy(), ...)

and in populate_context_post_run() calls self._rba_fill_context(context).

Quota suspension (user decision 2026-11-22; rba_harness.drive): after QUOTA_RETRY_SEC of quota errors, _rba_suspend
stops the agent's processes, removes its credentials, writes the marker <agent logs>/rba/suspend.json and waits for
the host side (slotd's contrib/rb_suspend.py, announced by RBB_SUSPEND_HANDLER), which stops Harbor before its
verifier, commits the container and frees the slot. resume_from (a resume plan from contrib/rb_resume.py) resumes
such a trial: _rba_restore copies the session (and the /tmp snapshot, and in artifacts mode the submission) into the
new trial before the first turn, which continues the session with the continuation message.
"""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any, Literal

from harbor.agents.installed.base import (
    AgentAuthenticationError,
    ApiUsageLimitError,
    ContextWindowExceededError,
    ModelNotFoundError,
)
from harbor.utils.env import is_sensitive_env_key
from pydantic import BaseModel, Field, field_validator

from . import rba_harness

# Errors after which resuming the session cannot help: the run stops and reports them (the same for every agent).
FATAL_ERRORS = (AgentAuthenticationError, ApiUsageLimitError, ContextWindowExceededError, ModelNotFoundError)
# ... except an exhausted quota (Harbor's ApiUsageLimitError): retried for quota_retry_min, then the run is suspended
QUOTA_ERRORS = (ApiUsageLimitError,)
RESUME_FORMAT = "rbb-resume/1"   # the resume plan of contrib/rb_resume.py


def _accept_compose_reset_tag() -> None:
    """A resumed trial's Compose override (contrib/rb_resume.py) removes the task's build with Compose's `build: !reset
    null`, so that the committed image is used and never rebuilt over. Harbor 0.24 also reads the run's Compose files
    with yaml.safe_load (docker.py, _egress_controlled_service_names: which services have their own networking), which
    stops at the unknown tag; read it there as null (Harbor imports the agent before it starts the environment)."""
    try:
        import yaml
    except ImportError:
        return
    if "!reset" not in yaml.SafeLoader.yaml_constructors:
        yaml.SafeLoader.add_constructor("!reset", lambda loader, node: None)
    if "!override" not in yaml.SafeLoader.yaml_constructors:
        def _ov_ctor(loader, node):
            if isinstance(node, yaml.SequenceNode):
                return loader.construct_sequence(node, deep=True)
            if isinstance(node, yaml.MappingNode):
                return loader.construct_mapping(node, deep=True)
            return loader.construct_scalar(node)
        yaml.SafeLoader.add_constructor("!override", _ov_ctor)


_accept_compose_reset_tag()
# Long benchmark commands (`bench.py time`, `bench.py check`) routinely run 10-75 minutes; raise CLI tool shell
# timeouts from 2 minutes to 45 minutes (max 2 hours) so synchronous agent tool calls are not killed mid-check.
DEFAULT_TOOL_TIMEOUT_ENV = {
    "BASH_DEFAULT_TIMEOUT_MS": "2700000",
    "BASH_MAX_TIMEOUT_MS": "7200000",
    "CODEX_EXEC_TIMEOUT_MS": "2700000",
    "GEMINI_SHELL_TIMEOUT_MS": "2700000",
    "OPENHANDS_BASH_TIMEOUT_SEC": "2700",
}

RESTORE_STAGE = "/var/tmp/rbb-restore"
# Run as root in the container (artifacts-mode resume): each staged artifact over its place. A directory keeps the
# symlinks the image has there that the artifact copy lacks (Harbor's artifact download drops a virtualenv's
# interpreter links), and loses every other file the artifact copy does not have.
RESTORE_SCRIPT = r"""
import json, os, shutil, sys
for item in json.loads(sys.argv[1]):
    staged, target = item["staged"], item["target"]
    if item["type"] != "directory":
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy2(staged, target)
        continue
    os.makedirs(target, exist_ok=True)
    for root, dirs, files in os.walk(target, topdown=False):
        rel = os.path.relpath(root, target)
        for name in files + dirs:
            path = os.path.join(root, name)
            src = os.path.join(staged, rel, name)
            if os.path.lexists(src):
                # 12-07: copytree(symlinks=True) cannot lay a link over an existing entry ("File exists": a
                # virtualenv's lib64 -> lib, bin/python -> python3.12) nor a directory over a link: clear it
                if os.path.islink(src) or os.path.islink(path):
                    shutil.rmtree(path) if os.path.isdir(path) and not os.path.islink(path) else os.unlink(path)
                continue
            if os.path.islink(path):
                continue
            shutil.rmtree(path) if os.path.isdir(path) else os.unlink(path)
    shutil.copytree(staged, target, symlinks=True, dirs_exist_ok=True)
"""

# 12-07: the restore's interpreter; not every svc image has /usr/bin/python3, and never the
# candidate's own env, which is one of the restored targets
RESTORE_PYTHON = ('PY=; for c in /usr/bin/python3 /usr/local/bin/python3 /opt/py312/bin/python3.12 /opt/*-env/bin/python3 '
                  '/opt/*-env/bin/python /opt/*/bin/python3; do case "$c" in /opt/candidate-env/*) continue;; esac; '
                  '[ -x "$c" ] && { PY=$c; break; }; done; '
                  '[ -n "$PY" ] || { echo "rbb restore: no python3 in the image" >&2; exit 97; }; ')


class RBAOptions(BaseModel):
    """Agent kwargs of the harness (`--ak harness=none`, ...)."""
    harness: Literal["rba", "none"] = Field(
        default=rba_harness.DEFAULT_HARNESS,
        description="rba: process addendum, skill cards and goal-mode continuation; none: the plain task statement "
                    "and one run. In both modes the deadline is kept by the harness and never shown to the agent.",
    )
    continue_threshold_min: float = Field(
        default=rba_harness.DEFAULT_CONTINUE_THRESHOLD_MIN, ge=0,
        description="harness=rba: resume the session after a run only while more than this many minutes remain.",
    )
    max_continuations: int = Field(
        default=rba_harness.DEFAULT_MAX_CONTINUATIONS, ge=0,
        description="harness=rba: at most this many continuation turns.",
    )
    no_headroom_stop: int = Field(
        default=rba_harness.NO_HEADROOM_STOP, ge=0, le=0,
        description="harness=rba: must be 0 (user decision 2026-11-05): no reply ends the run early, it lasts until "
                    "the deadline; the addendum and the continuation message never offer an early stop.",
    )
    agent_timeout_sec: float | None = Field(
        default=None, gt=0,
        description="The agent's budget, for the deadline (scripts/run_trials.py sets it). Default: read from "
                    "Harbor's trial.",
    )
    api_pause_max_min: float = Field(
        default=rba_harness.DEFAULT_API_PAUSE_MAX_MIN, ge=0,
        description="Time lost to transient API errors (connection dropped, timeouts, 5xx, overloaded) is added to "
                    "the deadline, up to this many minutes, and the harness enforces that work deadline itself; "
                    "Harbor's agent timeout must be at least the budget plus this (scripts/run_trials.py "
                    "--api-pause-max-min sets both). 0: off, Harbor's agent timeout ends the run.",
    )

    quota_retry_min: float = Field(
        default=rba_harness.QUOTA_RETRY_SEC / 60, ge=0,
        description="On an exhausted balance or quota (HTTP 402, insufficient balance, exceeded quota): resume the "
                    "session with back-off for this many minutes after the first such error, then suspend the run "
                    "(user decision 2026-11-22: 10).",
    )
    suspend_wait_min: float = Field(
        default=rba_harness.SUSPEND_WAIT_SEC / 60, ge=0,
        description="A suspended run waits this long for the host side to take the trial over (it stops Harbor); "
                    "then it raises ApiQuotaSuspended and Harbor's verifier judges the run as it is.",
    )
    resume_from: str | None = Field(
        default=None,
        description="Resume a suspended trial: host path of its resume plan (resume.json of slotd's "
                    "contrib/rb_resume.py). The session (and the /tmp snapshot; in artifacts mode the submission) "
                    "is restored before the first turn, which continues the session with the continuation message; "
                    "the budget is the remaining one (scripts/run_trials.py --agent-timeout-min).",
    )

    @field_validator("harness", mode="before")
    @classmethod
    def _check_harness(cls, value: Any) -> Any:
        return rba_harness.check_mode(value) if isinstance(value, str) else value


class RBAHarnessMixin:
    """For BaseInstalledAgent subclasses whose options model includes RBAOptions."""

    _rba_record: rba_harness.HarnessRecord | None = None
    _rba_env: dict[str, str] | None = None
    _rba_secrets_digest: str | None = None
    _rba_resume_plan: dict[str, Any] | None = None
    _rba_resume_first = False

    async def _exec(self, environment, command: str, user=None, env=None, cwd=None, timeout_sec=None):
        """Every command of the agent (both modes): credentials in `env` (names Harbor treats as sensitive: *KEY*,
        *TOKEN*, *SECRET*, ...) do not go on `docker compose exec`'s command line, which other users of the host can
        read. They are copied into the container once as SECRETS_FILE (agent-owned, 0600) and the command sources it
        first; the rest of `env` is passed as before."""
        merged_env = dict(DEFAULT_TOOL_TIMEOUT_ENV, **(env or {})) if getattr(self, "_rba_record", None) is not None else dict(env or {})
        env = merged_env or None
        secrets = {key: value for key, value in (env or {}).items() if value and is_sensitive_env_key(key)}
        if secrets:
            await self._rba_stage_secrets(environment, secrets)
            env = {key: value for key, value in env.items() if key not in secrets} or None
            command = rba_harness.source_secrets_prefix() + command
        return await super()._exec(environment, command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)

    async def _rba_stage_secrets(self, environment, secrets: dict[str, str]) -> None:
        """Write the credentials to a root-only host file (0600 in a 0700 directory), copy it into the container with
        the environment's copy API (paths only on the command line), delete the host file, then make the container
        copy agent-owned and 0600. Skipped when the same credentials are already there."""
        text = rba_harness.secrets_file_text(secrets)
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest == self._rba_secrets_digest:
            return
        await super()._exec(environment, f"mkdir -p {rba_harness.DEADLINE_DIR} && chmod 0755 "
                                         f"{rba_harness.DEADLINE_DIR}", user="root")
        with tempfile.TemporaryDirectory(prefix="rbb-agent-") as tmp:      # mkdtemp: 0700
            path = Path(tmp) / "agent-secrets.sh"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as handle:
                handle.write(text)
            try:
                await environment.upload_file(path, rba_harness.SECRETS_FILE)
            finally:
                path.unlink(missing_ok=True)
        owner = getattr(environment, "default_user", None)
        await super()._exec(environment, rba_harness.secure_secrets_command(owner), user="root")
        self._rba_secrets_digest = digest

    async def _rba_remove_secrets(self, environment) -> None:
        """At the end of the agent's run (best effort): the credentials file goes before the verifier runs."""
        if self._rba_secrets_digest is None:
            return
        try:
            await super()._exec(environment, rba_harness.remove_secrets_command(), user="root")
            self._rba_secrets_digest = None
        except BaseException as exc:  # noqa: BLE001 - also on cancellation; the container is removed after the trial
            notes = getattr(self, "_rba_notes", None)
            if notes is not None:
                notes.append(f"credentials file not removed ({type(exc).__name__})")

    def _rba_mode(self) -> str:
        return self.options.harness

    async def _rba_start(self, environment, instruction: str) -> str:
        """At the start of the agent's run: the deadline (the harness's own, for its stop rules; not shown to the
        agent), and with harness=rba the skill cards and the addendum. Returns the first prompt."""
        start = time.time()
        if self.options.agent_timeout_sec is not None:
            timeout, source = float(self.options.agent_timeout_sec), "agent_timeout_sec option"
        else:
            timeout = rba_harness.discover_agent_timeout_sec()
            source = "harbor trial" if timeout is not None else None
        deadline = rba_harness.deadline_epoch(start, timeout)
        plan = self._rba_resume_plan = self._rba_load_resume()
        task_env = getattr(environment, "task_env_config", None)
        task = rba_harness.task_name(getattr(task_env, "workdir", None))
        mode = self._rba_mode()
        self._rba_record = rba_harness.HarnessRecord(
            mode=mode, task=task, deadline=deadline, started_at=start,
            gpu_wait_pause_max_sec=(float(os.environ.get("GPU_WAIT_PAUSE_MAX_SEC", "14400"))
                                    if os.environ.get("RBB_HOST_LEASE_SOCK") or os.environ.get("GPU_LEASE_SOCK") else 0),
            timeout_sec=timeout, timeout_source=source,
            threshold_sec=self.options.continue_threshold_min * 60, max_continuations=self.options.max_continuations,
            no_headroom_stop=self.options.no_headroom_stop, api_pause_max_sec=self.options.api_pause_max_min * 60)
        if plan is not None:
            self._rba_record.resume = {key: plan.get(key) for key in (
                "from_job", "host", "mode", "fidelity", "budget_sec", "used_sec", "left_sec", "trial_dir")}
        self._rba_notes: list[str] = []
        self._rba_env = {}                  # nothing about the time reaches the agent's environment
        if deadline is None:
            self._rba_notes.append("no agent timeout known: no deadline, no continuation")
        # a resumed trial gets the original trial's text (its whole budget, not the remaining one)
        prompt = rba_harness.instruction_for_budget(instruction, float(plan["budget_sec"]) if plan else timeout)
        if mode == "rba":
            await self._rba_install_skills(environment)
            prompt = rba_harness.instruction_with_addendum(prompt, task, self.options.no_headroom_stop == 0)
        if plan is not None:
            await self._rba_restore(environment, plan)
        self._rba_save()
        return prompt

    # ------------------------------------------------------------------------------------------- resume
    def _rba_load_resume(self) -> dict[str, Any] | None:
        path = getattr(self.options, "resume_from", None)
        if not path:
            return None
        plan = json.loads(Path(path).read_text())
        if not isinstance(plan, dict) or plan.get("format") != RESUME_FORMAT or not plan.get("budget_sec"):
            raise ValueError(f"resume_from {path}: not a {RESUME_FORMAT} plan with budget_sec")
        return plan

    async def _rba_restore(self, environment, plan: dict[str, Any]) -> None:
        """Before the first turn of a resumed trial: the suspended trial's session into this trial's agent logs (both
        Claude Code's CLAUDE_CONFIG_DIR and Codex's sessions are <agent logs>/sessions), in artifacts mode its
        submission (task tree, switches.json, candidate-env, WORK_LOG.md), and its /tmp snapshot into the host
        directory this trial's /tmp is mounted from (after the startup emptied it). The first turn then continues the
        session (no session: it starts over with the task statement). Recorded in <agent logs>/rba/resume.json."""
        restored: dict[str, Any] = {}
        user = getattr(environment, "default_user", None)
        owner = None if user in (None, "", "root", 0) else str(user)
        sessions = plan.get("sessions_dir")
        if sessions and Path(sessions).is_dir():
            target = self.logs_dir / "sessions"
            await asyncio.to_thread(shutil.copytree, sessions, target, symlinks=True, dirs_exist_ok=True)
            if owner:
                await self.exec_as_root(environment, command=f"chown -R {shlex.quote(owner)} "
                                                             f"{shlex.quote((self.environment_logs_dir / 'sessions').as_posix())}")
            restored["session"] = sessions
        else:
            self._rba_notes.append("resume: no session to restore; the first turn starts over")
        if plan.get("mode") == "artifacts":
            restored["artifacts"] = await self._rba_restore_artifacts(environment, plan, owner)
        snapshot = plan.get("tmp_snapshot")
        if snapshot and Path(snapshot).is_dir():
            mount = await asyncio.to_thread(self._rba_tmp_mount)
            if mount:
                done = await asyncio.to_thread(subprocess.run, ["cp", "-a", f"{snapshot}/.", f"{mount}/"],
                                               capture_output=True, text=True)
                if done.returncode:
                    self._rba_notes.append(f"resume: /tmp snapshot not fully restored: {done.stderr[-300:]}")
                restored["tmp"] = {"from": snapshot, "to": mount, "exit": done.returncode}
            else:
                self._rba_notes.append("resume: /tmp snapshot not restored (no host directory mounted at /tmp)")
        self._rba_resume_first = bool(restored.get("session"))
        record = {"plan": plan, "restored": restored, "first_turn": "continuation" if self._rba_resume_first
                  else "task statement", "time": time.time()}
        path = self.logs_dir / rba_harness.STATE_DIRNAME / "resume.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1) + "\n")

    async def _rba_restore_artifacts(self, environment, plan: dict[str, Any], owner: str | None) -> list[str]:
        """Artifacts mode (no committed image, lower fidelity): what Harbor downloaded at the end of the suspended
        trial (artifacts/manifest.json; /logs excluded) and its WORK_LOG.md (the verifier's copy), staged in the
        container and put in place as root (RESTORE_SCRIPT), owned by the agent user."""
        trial = Path(plan["trial_dir"])
        manifest = json.loads((trial / "artifacts" / "manifest.json").read_text())
        items = []
        await self.exec_as_root(environment, command=f"rm -rf {RESTORE_STAGE} && mkdir -p {RESTORE_STAGE}")
        entries = [e for e in manifest if e.get("status") == "ok" and not str(e.get("source", "")).startswith("/logs")]
        if plan.get("work_log") and Path(plan["work_log"]).is_file():
            entries.append({"source": rba_harness.WORK_LOG, "destination": plan["work_log"], "type": "file"})
        for index, entry in enumerate(entries):
            local = trial / entry["destination"]
            staged = f"{RESTORE_STAGE}/{index}"
            if entry.get("type") == "directory":
                await environment.upload_dir(local, staged)
            else:
                await environment.upload_file(local, staged)
            items.append({"staged": staged, "target": entry["source"], "type": entry.get("type")})
        chown = (" && chown -R %s %s" % (shlex.quote(owner), " ".join(shlex.quote(i["target"]) for i in items))
                 if owner and items else "")
        await self.exec_as_root(environment, command=(
            f"{RESTORE_PYTHON}\"$PY\" -I -c {shlex.quote(RESTORE_SCRIPT)} {shlex.quote(json.dumps(items))}{chown}"
            f" && rm -rf {RESTORE_STAGE}"))
        return [i["target"] for i in items]

    def _rba_tmp_mount(self) -> str | None:
        """The host directory mounted at /tmp in this trial's main container (Harbor's Compose project is
        <trial name, lower case>__env)."""
        project = self.logs_dir.parent.name.lower() + "__env"
        ids = subprocess.run(["docker", "ps", "-q", "--filter", f"label=com.docker.compose.project={project}",
                              "--filter", "label=com.docker.compose.service=main"],
                             capture_output=True, text=True).stdout.split()
        for cid in ids:
            out = subprocess.run(["docker", "inspect", "-f", "{{json .Mounts}}", cid], capture_output=True, text=True)
            try:
                for mount in json.loads(out.stdout or "[]"):
                    if mount.get("Destination") == "/tmp" and mount.get("Source"):
                        return mount["Source"]
            except ValueError:
                pass
        return None

    async def _rba_install_skills(self, environment) -> None:
        """Copy the skill cards to SKILLS_TARGET, root-owned and read-only for the agent."""
        target = shlex.quote(rba_harness.SKILLS_TARGET)
        parent = shlex.quote(rba_harness.SKILLS_TARGET.rpartition("/")[0])
        checks = " && ".join(
            f"test -r {target}/{shlex.quote(name)}/SKILL.md && test -s {target}/{shlex.quote(name)}/SKILL.md"
            for name, _ in rba_harness.SKILLS
        )
        try:
            await self.exec_as_root(environment, command=f"rm -rf {target} && mkdir -p {parent}")
            await environment.upload_dir(rba_harness.SKILLS_SOURCE, rba_harness.SKILLS_TARGET)
            await self.exec_as_root(environment, command=(
                f"chown -R root:root {target} && chmod -R u=rwX,go=rX {target} && "
                f"{checks}"))
        except Exception as exc:
            self._rba_record.stop_reason = "skill installation failed"
            self._rba_notes.append(f"skill cards not installed: {type(exc).__name__}")
            self._rba_save()
            raise RuntimeError("RBA requires all five skill cards") from exc

    def _rba_policy(self) -> rba_harness.ContinuationPolicy | None:
        if self._rba_mode() != "rba":
            return None
        return rba_harness.ContinuationPolicy(threshold_sec=self.options.continue_threshold_min * 60,
                                              max_continuations=self.options.max_continuations,
                                              no_headroom_stop=self.options.no_headroom_stop)

    def _rba_budget(self) -> str:
        record = self._rba_record
        return rba_harness.budget_label(record.timeout_sec if record else None)

    def _rba_pause_probe(self) -> float:
        """Seconds of the running turn spent waiting on API retries, as the agent's client reports them live (the
        wrappers that can see it override this; the harness otherwise counts whole API-error turns only)."""
        return 0.0

    async def _rba_stop_agent(self, environment) -> None:
        """At the work deadline the harness enforces (API pauses on): stop every process of the agent user, as the
        verifier does before judging, so that nothing of the agent's outlives its time."""
        user = getattr(environment, "default_user", None)
        if environment is None or user in (None, "", "root", 0):
            return
        try:
            await super()._exec(environment, f"pkill -KILL -u {shlex.quote(str(user))} || true", user="root")
        except BaseException as exc:  # noqa: BLE001 - best effort; the verifier stops them again
            notes = getattr(self, "_rba_notes", None)
            if notes is not None:
                notes.append(f"agent processes not stopped at the work deadline ({type(exc).__name__})")

    # ------------------------------------------------------------------------------------------- suspension
    async def _rba_before_suspend(self, environment) -> None:
        """Wrapper hook: remove what else of the agent's must not stay in the container (login states)."""

    async def _rba_suspend(self, environment, record: rba_harness.HarnessRecord) -> None:
        """The harness suspends the run (API quota still exhausted after quota_retry_min): stop the agent's processes,
        remove its credentials (the container is committed), write the marker for the host side and wait for it.
        The host side (RBB_SUSPEND_HANDLER set) stops Harbor while this waits, so Harbor never reaches its verifier;
        without one, or when it does not act within suspend_wait_min, this returns and the harness raises
        ApiQuotaSuspended (the verifier then judges the run as it is; the marker says so)."""
        await self._rba_stop_agent(environment)
        await self._rba_remove_secrets(environment)
        await self._rba_before_suspend(environment)
        now = time.time()
        last = record.turns[-1] if record.turns else None
        error = ((last.extra or {}).get("api_error") or (last.final_text or "")[-300:] or last.error or "") if last else ""
        handler = os.environ.get(rba_harness.SUSPEND_HANDLER_ENV)
        user = getattr(environment, "default_user", None)
        marker = {"format": "rbb-suspend-marker/1", "state": "waiting-for-host", "reason": "api-quota",
                  "stop_reason": record.stop_reason, "time": now, **rba_harness.suspend_info(record, now),
                  "task": record.task, "agent": type(self).__name__, "model": getattr(self, "model_name", None),
                  "agent_user": None if user is None else str(user), "trial_dir": str(self.logs_dir.parent),
                  "turns": len(record.turns), "api_quota_turns": sum(1 for t in record.turns if t.api_quota),
                  "session_id": next((t.session_id for t in reversed(record.turns) if t.session_id), None),
                  "last_error": str(error)[:500], "resume": record.resume, "host_handler": bool(handler)}
        self._rba_write_marker(marker)
        self._rba_save()
        if not handler:
            self._rba_notes.append("api-quota suspended without a host-side handler: the verifier judges the run")
            self._rba_write_marker(dict(marker, state="no-handler"))
            return
        end = time.time() + self.options.suspend_wait_min * 60
        while time.time() < end:
            await asyncio.sleep(min(5.0, max(0.01, end - time.time())))
        self._rba_notes.append("api-quota suspended, but the host side did not take the trial over within %.0f min"
                               % self.options.suspend_wait_min)
        self._rba_write_marker(dict(marker, state="handler-timeout"))
        self._rba_save()

    def _rba_write_marker(self, marker: dict[str, Any]) -> None:
        path = self.logs_dir / rba_harness.STATE_DIRNAME / rba_harness.SUSPEND_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(marker, indent=1) + "\n")
        os.replace(tmp, path)

    async def _rba_drive(self, run_turn, first_prompt: str, environment=None,
                         can_resume=lambda: True) -> rba_harness.HarnessRecord:
        try:
            return await rba_harness.drive(
                run_turn, first_prompt=first_prompt, record=self._rba_record, policy=self._rba_policy(),
                budget=self._rba_budget(), is_fatal=lambda exc: isinstance(exc, FATAL_ERRORS),
                can_resume=can_resume, on_update=lambda record: self._rba_save(),
                pause_intervals=getattr(self, "_rba_pause_intervals", None),
                pause_probe=self._rba_pause_probe, on_deadline=lambda: self._rba_stop_agent(environment),
                is_quota=lambda exc: isinstance(exc, QUOTA_ERRORS),
                on_suspend=lambda record: self._rba_suspend(environment, record),
                quota_retry_sec=self.options.quota_retry_min * 60, first_resume=self._rba_resume_first)
        finally:
            if environment is not None:
                await self._rba_remove_secrets(environment)
                self._rba_save()

    def _rba_save(self) -> None:
        record = self._rba_record
        if record is None:
            return
        data = record.to_json()
        data["notes"] = list(getattr(self, "_rba_notes", []))
        path = self.logs_dir / rba_harness.STATE_DIRNAME / "harness.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=1) + "\n")
        except OSError as exc:
            self.logger.debug(f"Failed to write {path}: {exc}")

    def _rba_fill_context(self, context) -> None:
        """Turns, continuations and tool calls of the harness into the agent result's metadata."""
        record = self._rba_record
        if record is None:
            return
        if record.turns and record.turns[-1].ended is None:
            record.turns[-1].ended = time.time()     # cut off by Harbor's agent timeout
            record.stop_reason = record.stop_reason or "agent timeout (Harbor)"
            self._rba_save()
        context.metadata = {**(context.metadata or {}), "researchboost_harness": record.metadata()}
