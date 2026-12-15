"""Exercise the blind CLI with real subprocesses and a deterministic proposal fixture."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


EVAL = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL))
from transfer_revision import tree_digest


class TransferEntry(unittest.TestCase):
    def test_subprocess_visibility_and_frozen_verification(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed"
            seed.mkdir()
            (seed / "runtime.py").write_text("value = 1\n")
            patch = "--- a/runtime.py\n+++ b/runtime.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"
            def program(name, body):
                path = root / name
                path.write_text("#!" + sys.executable + "\n" + body)
                path.chmod(0o700)
                return path
            program("cc-gpt", 'print("ANTHROPIC_MODEL=gpt-6.3-astra")')
            program("claude", f"""
import json, os, sys
text=sys.stdin.read()
assert "hidden-sentinel" not in text and "private-sentinel" not in text and {str(root)!r} not in text
assert not os.path.exists("runtime.py") and not os.environ.get("TEST_PRIVATE_ENV")
assert sys.argv[sys.argv.index("--tools")+1]==""
request=json.loads(text)
views=request['task']['source_views']
action={{"action":"read","path":"runtime.py"}} if not views else {{"patch":{patch!r}}}
if views: assert views[0]['response']['text']=='value = 1\\n'
print(json.dumps(dict(modelUsage={{'gpt-6.3-astra':{{}}}}, result=json.dumps(dict(hypothesis='test edit',source=json.dumps(action))))))
""")
            worker = program("worker", f"""
import argparse, hashlib, json, pathlib, sys
sys.path.insert(0,{str(EVAL)!r})
from transfer_revision import tree_digest
p=argparse.ArgumentParser()
for k in ['case','tree','output']: p.add_argument('--'+k)
a=p.parse_args()
payload=sys.stdin.buffer.read()
tree=pathlib.Path(a.tree)
elapsed=4 if (tree/'runtime.py').read_text()=='value = 1\\n' else 2
with open({str(root/'invocations')!r},'a') as f: f.write(payload.decode()+'\\n')
pathlib.Path(a.output).write_text(json.dumps(dict(valid=True,elapsed_ms=elapsed,profile={{'private-sentinel':1}},
    workload_sha256=hashlib.sha256(payload).hexdigest(),tree_sha256=tree_digest(tree))))
""")
            public, hidden, frozen = [root / s for s in ("public", "hidden", "frozen")]
            public.write_bytes(b"public-input")
            hidden.write_bytes(b"hidden-sentinel")
            common = ["--case","bs8","--seed",str(seed),"--seed-sha256",tree_digest(seed),
                      "--holdout",str(hidden),"--cpu-worker",str(worker),"--worker-timeout","10"]
            env = dict(os.environ, PATH=str(root)+os.pathsep+os.environ["PATH"], TEST_PRIVATE_ENV="hidden-sentinel")
            def invoke(phase, *extra):
                subprocess.run([sys.executable, EVAL/"run_transfer_blind.py", phase, *common, *extra],
                               env=env, check=True, timeout=30)
            invoke("select","--public",public,"--rounds","1","--seconds","15","--output",frozen)
            contents = frozen.read_bytes()
            self.assertEqual(json.loads(contents)["holdout_sha256"],sha256(hidden.read_bytes()).hexdigest())
            self.assertEqual((root/"invocations").read_text().splitlines(),["public-input","public-input","hidden-sentinel"])
            invoke("verify","--frozen",frozen,"--gpu-worker",worker,"--output",root/"verified")
            self.assertEqual(json.loads((root/"verified").read_text())["gpu"]["speedup"],2)
            self.assertEqual(frozen.read_bytes(), contents)


if __name__ == "__main__":
    unittest.main()
