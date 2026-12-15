"""Apply an RBA revision to a disposable copy of the pinned native framework tree."""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import subprocess
import time

from blind_process import CandidateError


def tree_digest(root):
    """Hash paths, file contents, executable bits and relative symlinks consistently across hosts."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a framework directory")
    digest = sha256()
    for path in sorted(root.rglob("*"), key=lambda path: path.relative_to(root).as_posix()):
        relative = path.relative_to(root)
        if any(part.casefold() == ".git" for part in relative.parts):
            raise ValueError("Unexpected repository metadata")
        if path.is_symlink():
            target = path.readlink()
            if target.is_absolute() or not path.resolve().is_relative_to(root):
                raise ValueError("Symlink leaves the submitted tree")
            kind, contents = "link", os.fsencode(target)
        elif path.is_dir():
            kind, contents = "dir", b""
        elif path.is_file():
            kind = "exec" if path.stat().st_mode & 0o111 else "file"
            with path.open("rb") as stream:
                contents = sha256()
                while block := stream.read(1 << 20):
                    contents.update(block)
                contents = contents.digest()
        else:
            raise ValueError("Unsupported file type")
        for value in (os.fsencode(relative.as_posix()), kind.encode(), contents):
            digest.update(len(value).to_bytes(8, "big"))
            digest.update(value)
    return digest.hexdigest()


def revision(seed_digest, patch=""):
    return json.dumps({"seed_sha256": seed_digest, "patch": patch}, sort_keys=True)


@contextmanager
def checkout(seed, seed_digest, source, *, with_digest=False):
    try:
        proposal = json.loads(source)
    except (TypeError, ValueError) as exc:
        raise CandidateError("Invalid revision") from exc
    if (not isinstance(proposal, dict) or set(proposal) != {"seed_sha256", "patch"}
            or proposal["seed_sha256"] != seed_digest or not isinstance(proposal["patch"], str)):
        raise CandidateError("Revision does not identify the expected seed and patch")
    with TemporaryDirectory() as staging:
        root = Path(staging).resolve() / "submission"
        shutil.copytree(seed, root, symlinks=True)
        if tree_digest(root) != seed_digest:
            raise RuntimeError("The native seed differs from its pinned digest")
        actual_digest = seed_digest
        if proposal["patch"]:
            env = {"PATH": os.defpath, "HOME": staging, "GIT_CONFIG_NOSYSTEM": "1",
                   "GIT_CEILING_DIRECTORIES": staging}
            try:
                patch_bytes = proposal["patch"].encode("utf-8")
            except UnicodeEncodeError as exc:
                raise CandidateError("Invalid patch encoding") from exc
            applied = subprocess.run(["git", "apply", "--no-index", "--whitespace=nowarn", "-"],
                                     input=patch_bytes, cwd=root, env=env,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if applied.returncode:
                raise CandidateError("Patch does not apply to the seed")
            try:
                actual_digest = tree_digest(root)
            except (ValueError, RuntimeError, OSError) as exc:
                raise CandidateError("Invalid patched tree") from exc
        yield (root, actual_digest) if with_digest else root


def tree_evaluator(seed, seed_digest, run, *, oom_types=()):
    """Adapt public, CPU holdout or GPU holdout scorers to the RBA source-string interface."""
    def evaluate(source, *workload):
        from blind_loop import evaluate_workload
        with checkout(seed, seed_digest, source, with_digest=True) as (root, actual_digest):
            observed = evaluate_workload(run, root, *workload, oom_types=oom_types)
            if observed.tree_sha256 is not None and observed.tree_sha256 != actual_digest:
                raise ValueError("Worker source tree differs from its staged revision")
            return replace(observed, tree_sha256=actual_digest)
    return evaluate


def source_page(root, request):
    """Read only from a digest-checked, immutable seed. All offsets are zero-based."""
    action = request.get("action")
    path = request.get("path", ".")
    offset = request.get("offset", 0)
    if not isinstance(path, str) or Path(path).is_absolute() or type(offset) is not int or offset < 0:
        raise ValueError("Invalid source location")
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Invalid source location")
    if action == "read" and target.is_file():
        content = target.read_text(encoding="utf-8")
        page = content[offset:offset + 12000]
        return {"text": page, "next_offset": offset + len(page) if offset + len(page) < len(content) else None}
    if action == "list" and target.is_dir():
        items = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
    elif action == "search" and target.is_dir():
        query = request.get("text")
        if not isinstance(query, str) or not query:
            raise ValueError("A literal search string is required")
        def hits():
            for p in sorted(target.rglob("*")):
                if not p.is_file() or p.is_symlink():
                    continue
                try:
                    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
                except UnicodeDecodeError:
                    continue
                start = 0
                for number, line in enumerate(lines, 1):
                    if query in line:
                        yield {"path": p.relative_to(root).as_posix(), "line": number, "offset": start}
                    start += len(line)
        items = hits()
    else:
        raise ValueError("Unknown operation or incompatible source location")
    page = list(islice(items, offset, offset + 101))
    return {"items": page[:100], "next_offset": offset + 100 if len(page) > 100 else None}


def tree_proposal(seed, seed_digest, propose):
    """Let a tool-less model browse the public seed and propose cumulative patches in an RBA round."""
    contract = (
        "The current source is a cumulative unified diff against a fixed public source tree. "
        "In your source string return JSON. To inspect the unmodified tree use action list, read, "
        "or search with a relative path (default .), optional offset, and literal text for search. "
        "Set tree to current to inspect the working revision, or seed for the unmodified tree (default). "
        "Read offsets count characters. List and search offsets count results. To submit, return "
        "an object containing patch, the complete cumulative unified diff against the unmodified tree."
    )
    def inspect(seed_root, stack, task, current, feedback, deadline):
        current_root = None
        views = []
        while (remaining := deadline - time.monotonic()) > 0:
            context = dict(workload=task, revision_protocol=contract, source_views=views)
            reply = propose(context, current, feedback, timeout=remaining)
            try:
                message = json.loads(reply["source"])
                if not isinstance(message, dict):
                    raise ValueError("Expected an object")
                if set(message) == {"patch"} and isinstance(message["patch"], str):
                    return dict(hypothesis=reply["hypothesis"], source=revision(seed_digest, message["patch"]))
                view = message.get("tree", "seed")
                if view == "current":
                    if current_root is None:
                        current_root = (seed_root if current == revision(seed_digest) else
                                        stack.enter_context(checkout(seed, seed_digest, current)))
                    root = current_root
                elif view == "seed":
                    root = seed_root
                else:
                    raise ValueError("Unknown source tree")
                response = source_page(root, message)
            except (ValueError, OSError, RuntimeError):
                response = {"error": "Invalid source request"}
            views.append({"request": reply["source"], "response": response})
        raise TimeoutError("Source inspection exhausted the proposal budget")
    def submit(task, current, feedback, *, timeout):
        deadline = time.monotonic() + timeout
        with ExitStack() as stack:
            root = stack.enter_context(checkout(seed, seed_digest, revision(seed_digest)))
            return inspect(root, stack, task, current, feedback, deadline)
    return submit
