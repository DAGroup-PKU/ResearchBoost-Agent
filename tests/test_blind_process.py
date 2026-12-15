import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from blind_process import CandidateError, run_candidate


if __name__ == "__main__":
    image = subprocess.check_output(["docker", "image", "inspect", "python:3.12-slim",
                                     "--format", "{{.Id}}"], text=True).strip()
    source = b"""
from pathlib import Path
import json, os
request = json.loads(input())
mount = Path('/tmp')
print(json.dumps([request['value'] + 1, os.getuid(), sorted(p.name for p in mount.iterdir()),
                  Path('/var/run/docker.sock').exists(), Path(request['private']).exists()]))
"""
    result = run_candidate(image, source, {"value": 4, "private": str(Path(__file__).resolve())})
    assert result == [5, 65534, [], False, False], result
    try:
        run_candidate(image, b"print('x' * 8192)", {}, max_output=100)
    except CandidateError:
        pass
    else:
        raise AssertionError("oversized output accepted")
    print("Disposable candidate subprocess returned JSON with no host mounts.")
