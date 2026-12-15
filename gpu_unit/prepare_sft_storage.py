"""Export tensor storage descriptors required by the CPU autograd boundaries."""
import argparse
import json
from pathlib import Path


def storage(profile):
    def tensor(desc):
        return {k: desc[k] for k in ("store", "shape", "stride", "offset", "dtype", "nbytes")}
    result = dict(inputs=list(map(tensor, profile["inputs"])), saved=list(map(tensor, profile["saved"])),
                  output=tensor(profile["output"]))
    if "peak_delta_bytes" in profile:
        result["peak_delta_bytes"] = {k: profile["peak_delta_bytes"][k] for k in ("forward", "backward")}
    return result


def prepare(profiles, data, output):
    def emit(path, name, project):
        rows = json.loads(path.read_text())["entries"]
        with (output / name).open("x") as stream:
            json.dump(dict(entries=[project(r) for r in rows]), stream)
    def device(row, collection):
        keep = {k: row[k] for k in ("rank", "world", "rows", "ends")}
        if collection == "primitives":
            keep["comm"] = row["comm"]
        keep[collection] = {name: storage(value) for name, value in row[collection].items()}
        return keep
    gdn_sep_by_rank = {}
    gdn_sep_path = data / "train_gdn_sep_inproj_cp8_sm90.json"
    if gdn_sep_path.is_file():
        gdn_sep_doc = json.loads(gdn_sep_path.read_text())
        if gdn_sep_doc.get("schema") != "sft_gdn_sep_inproj_cp8_v1":
            raise ValueError(f"Unexpected GDN sep_inproj schema: {gdn_sep_doc.get('schema')}")
        entries = gdn_sep_doc.get("entries")
        if not isinstance(entries, list):
            raise ValueError("Malformed GDN sep_inproj calibration entries")
        for row in entries:
            gdn_sep_by_rank[row["rank"]] = row
        if len(gdn_sep_by_rank) != len(entries):
            raise ValueError("Duplicate ranks in GDN sep_inproj calibration")
    def gdn_entry(row):
        entry = device(row, "profiles")
        if gdn_sep_by_rank:
            sep_row = gdn_sep_by_rank.get(entry["rank"])
            if sep_row is None or any(sep_row.get(k) != entry[k] for k in ("rank", "world", "rows", "ends")):
                raise ValueError(f"GDN sep_inproj calibration does not match seed rank {entry['rank']}")
            entry["profile_variants"] = {
                "sep_inproj": {name: storage(value) for name, value in sep_row["profiles"].items()}
            }
        return entry
    emit(profiles / "seed_gdn_peak_cp8.json", "gdn.json", gdn_entry)
    for path in data.glob("train_attn_*_cp8_sm90.json"):
        if path.name == "train_attn_core_split_cp8_sm90.json":
            continue
        emit(path, path.name, lambda r: device(r, "primitives"))
    def loss(row):
        keep = {k: row[k] for k in ("response", "active_rows")}
        keep.update({k: row[k] for k in ("log_probs_chunk_size", "calculate_per_token_loss",
                                         "recompute_loss_function") if k in row})
        keep["norm"] = storage(row["norm"])
        return keep
    emit(profiles / "sft_boundary.json", "loss.json", loss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profiles", "data", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.profiles, args.data, args.output)
