"""Recount a complete paired VQMIVC reference trim study from its saved records."""

import argparse
from itertools import product
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vguard.run_state import file_sha256, utterance_seed, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def crop_file(directory, variant, utterance):
    name = utterance + ".wav" if variant == "native_trim" else "original.wav"
    return directory / "references" / variant / utterance / name


def verify_crop(primary, shard, variant, utterance, original, derived):
    import numpy as np
    import soundfile as sf

    keys = ("start", "end", "input_samples", "rate")
    a, b = (crop_file(d, variant, utterance) for d in (primary, shard))
    if (any(original[key] != derived[key] for key in keys)
            or file_sha256(a) != original["sha256"] or file_sha256(b) != derived["sha256"]):
        raise ValueError(f"Shard crop record differs: {variant}, {utterance}")
    samples_a, rate_a = sf.read(a, dtype="float64")
    samples_b, rate_b = sf.read(b, dtype="float64")
    if rate_a != rate_b or not np.array_equal(samples_a, samples_b):
        raise ValueError(f"Shard crop samples differ: {variant}, {utterance}")


def merge(primary, shards, out):
    protocol = read(primary / "protocol.json")
    refs, contents, variants = (protocol[key] for key in ("refs", "contents", "paths"))
    varying = {"refs", "planned_rows", "cohort_sha256", "assets", "reference_crops"}
    shared = {key: value for key, value in protocol.items() if key not in varying}
    shard_protocols = {directory: read(directory / "protocol.json") for directory in shards}
    sharded_refs = {u for p in shard_protocols.values() for u in p["refs"]}
    sources, rows, inputs, crops, claimed = [], {}, {}, {}, set()
    for index, directory in enumerate([primary, *shards]):
        shard_protocol = shard_protocols[directory] if index else protocol
        results = read(directory / "results.json")
        shard_refs = shard_protocol["refs"]
        used_refs = shard_refs if index else [u for u in refs if u not in sharded_refs]
        if index:
            if ({key: value for key, value in shard_protocol.items() if key not in varying} != shared
                    or not set(shard_refs) <= set(refs) or set(shard_refs) & claimed
                    or any(protocol["assets"].get(path) != digest for path, digest in shard_protocol["assets"].items())):
                raise ValueError(f"Shard protocol differs: {directory}")
            if results["completed_rows"] != shard_protocol["planned_rows"]:
                raise ValueError(f"Incomplete shard: {directory}")
            claimed.update(shard_refs)
        sources.append({"run": directory.name, "protocol_sha256": file_sha256(directory / "protocol.json"),
                        "results_sha256": file_sha256(directory / "results.json"), "references": used_refs})
        for row in results["rows"]:
            u, c, v = row["utterance"], row["content"], row["path"]
            if index == 0 and u in sharded_refs:
                continue
            if u not in shard_refs or (u, c, v) in rows:
                raise ValueError(f"Unexpected or duplicate shard row: {u}, {c}, {v}")
            rows[u, c, v] = row
            inputs[u, c, v] = directory / v / u / (c + ".wav")
        for v, u in product(protocol["reference_crops"], used_refs):
            record = shard_protocol["reference_crops"][v][u]
            if index:
                verify_crop(primary, directory, v, u, protocol["reference_crops"][v][u], record)
            crops[v, u] = crop_file(directory, v, u), record
    keys = list(product(refs, contents, variants))
    if rows.keys() != set(keys):
        raise ValueError("Merged results are incomplete")
    out.mkdir(parents=True, exist_ok=False)
    for u, c, v in keys:
        dest = out / v / u / (c + ".wav")
        dest.parent.mkdir(parents=True, exist_ok=True)
        copyfile(inputs[u, c, v], dest)
    for (v, u), (path, record) in crops.items():
        dest = crop_file(out, v, u)
        dest.parent.mkdir(parents=True, exist_ok=True)
        copyfile(path, dest)
        protocol["reference_crops"][v][u] = record
    write_json(out / "protocol.json", protocol)
    write_json(out / "results.json", {"completed_rows": len(keys), "planned_rows": len(keys),
                                     "source_runs": sources, "rows": [rows[key] for key in keys]})


def measures(row):
    identity = row["ge2e_predicted"] == row["utterance"].split("_")[0]
    mos = row["mos"] >= 3
    wer = row["wer_small_en"] <= .10
    full = identity and mos and wer
    if (identity, full) != (row["ge2e_identity_ok"], row["clean_full_quality_ok"]):
        raise ValueError(f"Inconsistent gates: {row['utterance']}, {row['content']}, {row['path']}")
    return identity, mos, wer, full


def audit(directory, verify_audio=False):
    protocol_path, result_path = (directory / name for name in ("protocol.json", "results.json"))
    protocol, result = map(read, (protocol_path, result_path))
    refs, contents, variants = (protocol[key] for key in ("refs", "contents", "paths"))
    if not refs or not contents or not variants or any(len(items) != len(set(items)) for items in (refs, contents, variants)):
        raise ValueError("Empty or duplicate protocol entries")
    baselines = [v for v in variants if not v.endswith("_trim")]
    if set(variants) != {v for base in baselines for v in (base, base + "_trim")}:
        raise ValueError("Missing paired reference trims")
    expected = set(product(variants, refs, contents))
    rows = result["rows"]
    pairs = {(r["path"], r["utterance"], r["content"]): r for r in rows}
    if pairs.keys() != expected or any(n != len(expected) for n in (
        len(rows), protocol["planned_rows"], result["planned_rows"], result["completed_rows"]
    )):
        raise ValueError("Incomplete or duplicate results")
    scores = {}
    for (variant, u, c), row in pairs.items():
        if row["conversion"]["seed"] != utterance_seed(protocol["seed"], f"{u}:{c}"):
            raise ValueError(f"Unexpected pair seed: {variant}, {u}, {c}")
        if verify_audio and file_sha256(directory / variant / u / (c + ".wav")) != row["sha256"]:
            raise ValueError(f"Audio digest mismatch: {variant}, {u}, {c}")
        scores[variant, u, c] = measures(row)

    def summary(variant, keys):
        items = [pairs[variant, u, c] for u, c in keys]
        outcomes = [scores[variant, u, c] for u, c in keys]
        return {"pairs": len(items), "identity_pass": sum(r[0] for r in outcomes),
                "mos_pass": sum(r[1] for r in outcomes), "wer_pass": sum(r[2] for r in outcomes),
                "full_pass": sum(r[3] for r in outcomes), "mos_mean": mean(r["mos"] for r in items),
                "wer_mean": mean(r["wer_small_en"] for r in items),
                "ge2e_margin_mean": mean(r["ge2e_margin"] for r in items)}

    def compare(base, trimmed, keys):
        before, after = (summary(v, keys) for v in (base, trimmed))
        gained, lost, identical = [], [], []
        for u, c in keys:
            old, new = scores[base, u, c][-1], scores[trimmed, u, c][-1]
            if new and not old:
                gained.append([u, c])
            if old and not new:
                lost.append([u, c])
            if pairs[base, u, c]["sha256"] == pairs[trimmed, u, c]["sha256"]:
                identical.append([u, c])
        return {"before": before, "after": after, "gained": gained, "lost": lost,
                "identical_audio_pairs": identical}

    comparisons = {}
    for base in baselines:
        trimmed = base + "_trim"
        crops = protocol["reference_crops"][trimmed]
        if set(crops) != set(refs):
            raise ValueError(f"Missing crop records: {trimmed}")
        if verify_audio and any(file_sha256(crop_file(directory, trimmed, u)) != crops[u]["sha256"] for u in refs):
            raise ValueError(f"Crop audio digest mismatch: {trimmed}")
        unchanged = [u for u in refs if crops[u]["start"] == 0 and crops[u]["end"] == crops[u]["input_samples"]]
        changed = [u for u in refs if u not in unchanged]
        comparison = compare(base, trimmed, list(product(refs, contents)))
        if not set(product(unchanged, contents)) <= {tuple(k) for k in comparison["identical_audio_pairs"]}:
            raise ValueError(f"An unchanged reference produced different audio: {trimmed}")
        comparison["trimmed_references"] = changed
        comparison["by_content"] = {c: compare(base, trimmed, list(product(refs, [c]))) for c in contents}
        comparisons[base] = comparison
    return {"protocol_sha256": file_sha256(protocol_path), "results_sha256": file_sha256(result_path),
            "audio_verified": verify_audio, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--verify-audio", action="store_true")
    parser.add_argument("--shard", type=Path, action="append", default=[])
    parser.add_argument("--merged-out", type=Path)
    args = parser.parse_args()
    if bool(args.shard) != bool(args.merged_out):
        parser.error("--shard and --merged-out must be used together")
    if args.shard:
        merge(args.study, args.shard, args.merged_out)
        args.study = args.merged_out
        args.verify_audio = True
    write_json(args.study / "paired-audit.json", audit(args.study, args.verify_audio))
