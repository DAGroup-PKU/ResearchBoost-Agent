"""Execution evidence for each isolated SFT run, including pre-fork imports."""
from inspect import CO_OPTIMIZED
import json
from pathlib import Path
import sys
from types import CodeType


def observe_edits(paths):
    # Keep code objects separate: a module's import or a class definition
    # spanning a method is not evidence that the method body was called.
    scopes = {name: {} for name in paths}
    if not scopes:
        return scopes
    if hasattr(sys, 'monitoring'):
        monitor = sys.monitoring
        tool = monitor.COVERAGE_ID
        monitor.use_tool_id(tool, 'sft-mesh')
        def line(code, number):
            if code.co_filename in scopes:
                scopes[code.co_filename].setdefault(code, set()).add(number)
            return monitor.DISABLE
        monitor.register_callback(tool, monitor.events.LINE, line)
        monitor.set_events(tool, monitor.events.LINE)
    else:
        def trace(frame, event, arg):
            code = frame.f_code
            if code.co_filename not in scopes:
                return None
            if event == 'line':
                scopes[code.co_filename].setdefault(code, set()).add(frame.f_lineno)
            return trace
        sys.settrace(trace)
    return scopes


def summarize(scopes):
    report = {}
    for path, calls in scopes.items():
        lines, guarded, bodies = set(), set(), set()
        defines_functions = False
        for code, seen in calls.items():
            lines.update(seen)
            if code.co_flags & CO_OPTIMIZED:
                bodies.update(seen)
                # Only lines belonging to this exact code object, bracketed
                # by its own executed lines. Not nested functions, callers,
                # module imports or gaps between two unrelated calls.
                first, last = min(seen), max(seen)
                guarded.update(n for _, _, n in code.co_lines() if n and first < n < last)
            elif any(isinstance(c, CodeType) and c.co_flags & CO_OPTIMIZED for c in code.co_consts):
                defines_functions = True
        report[path] = dict(lines=sorted(lines), guarded=sorted(guarded - lines),
                            bodies=sorted(bodies), defines_functions=defines_functions)
    return report


def record(scopes, directory, kind, rank):
    if scopes is not None:
        with (Path(directory) / f'{kind}-{rank}.json').open('x') as f:
            json.dump(summarize(scopes), f)
