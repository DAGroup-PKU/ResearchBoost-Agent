"""Build a pre-adaptation runtime tree from the original small-model submission."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile

# Pinned by auditing the historical small-model submission in each native launcher.
SGLANG = "qwen35moe_bs8/sglang"
SOURCES = {
    "bs8": [(SGLANG, "a69bb4c54d93d97fb5efeb36e7b694e191c41f60", ("python",))],
    "bs128": [(SGLANG, "aad24f8411e7efbdb120d4a27ad820755414a9ca", ("python",))],
    "sft": [("moe_sft/slime", "d71441706a663d7bb54a04069ac569476f117d9d",
             ("slime", "slime_plugins", "train.py", "scripts")),
            ("moe_sft/Megatron-LM", "740068643d8b19ba0a375d182e893ec72e82ff79",
             ("megatron", "pretrain_gpt.py", "model_provider.py", "gpt_builders.py"))],
}
SWITCHES = {
    "bs8": "86d0f36219de63b84e6c7f130d857f13dbfc4a882a1796afbefd16ef314a2979",
    "bs128": "fbfc21c655869b7bed2ea4b642e1c9a618115e1725ab9ae26ead21b8c5e7e520",
    "sft": "1df47424323d9dd09bc3fe6af0bb67c8a5506345bfd3c2798c05189493b1edc5",
}


def materialize(case, submission, destination, runnable_sft=False):
    raw = (submission / "switches.json").read_bytes()
    if sha256(raw).hexdigest() != SWITCHES[case]:
        raise ValueError("Switches differ from the historical small-model seed")
    if runnable_sft:
        if case != "sft":
            raise ValueError("Only the SFT benchmark has a separate runnable transfer control")
        switches = json.loads(raw)
        switches["environment"]["SLIME_RECOMPUTE_MOE_EVERY"] = "1"
        raw = json.dumps(switches, indent=2).encode()
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as staging:
        root = Path(staging) / "submission"
        for relative, commit, paths in SOURCES[case]:
            directory = root / relative
            directory.mkdir(parents=True)
            with TemporaryFile() as archive:
                subprocess.run(["git", "-C", submission / relative, "archive", "--format=tar", commit, "--", *paths],
                               stdout=archive, check=True)
                archive.seek(0)
                with tarfile.open(fileobj=archive) as tree:
                    tree.extractall(directory, filter="data")
        (root / "switches.json").write_bytes(raw)
        root.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=SOURCES)
    parser.add_argument("submission", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--runnable-sft", action="store_true")
    args = parser.parse_args()
    materialize(args.case, args.submission, args.destination, args.runnable_sft)
