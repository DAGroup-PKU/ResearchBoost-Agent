"""Compile and run proposed scalar C++ in the disposable public-only toolchain."""

from blind_process import CandidateError, run_candidate


# This code runs inside the candidate container. Only the trusted parent checks answers.
_BOOT = b"""
import json
from pathlib import Path
import resource
import subprocess
import tempfile

task = json.loads(input())
Path('main.cc').write_text(task['source'])
subprocess.run(['c++','-std=c++17','-O2','main.cc','-o','main'], check=True,
               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
resource.setrlimit(resource.RLIMIT_FSIZE, (1048576,1048576))
outputs = []
for data in task['inputs']:
    with tempfile.TemporaryFile() as out:
        subprocess.run(['./main'], input=data.encode(), stdout=out, stderr=subprocess.DEVNULL,
                       check=True, timeout=3)
        out.seek(0)
        outputs.append(out.read().decode())
print(json.dumps(outputs))
"""


def run_inputs(image, source, inputs):
    result = run_candidate(image, _BOOT, {"source": source, "inputs": inputs}, timeout=30, compile_cpp=True)
    if not isinstance(result, list) or len(result) != len(inputs) or any(type(x) is not str for x in result):
        raise CandidateError("Expected one text response for each policy invocation")
    return result


def run_one(image, source, data):
    return run_inputs(image, source, [data])[0]
