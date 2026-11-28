"""Score a proxy-only fallback policy using already evaluated paired waveforms."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_perturbation_cleanup import RETAINED, TRAJECTORY, selection
from scripts.run_quality_band_study import outcome, read
from vguard.run_state import file_sha256, write_json


NAME = "guarded_cleanup"
MAX_RELATIVE_EMBEDDING_RMS = .05
MIN_EXPORT_SNR_GAIN_DB = .45


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retention", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.retention / "protocol.json")
    refs, contents = protocol["references"], protocol["contents"]
    result_path = args.retention / "results.json"
    if file_sha256(result_path) != read(args.retention / "selection.json")["results_sha256"]:
        raise ValueError("Retention results changed after selection")
    data = read(result_path)["rows"]
    expected = {(u, c) for u in refs for c in contents}
    pairs = {name: {(r["utterance"], r["content"]): r for r in data[name]} for name in (TRAJECTORY, RETAINED)}
    if any(rows.keys() != expected or len(data[name]) != len(expected) for name, rows in pairs.items()):
        raise ValueError("Paired study incomplete or duplicated")
    args.out.mkdir(parents=True, exist_ok=False)
    files = [result_path, args.retention / "protocol.json", Path(__file__), Path("scripts/run_perturbation_cleanup.py")]
    policy = {"max_relative_embedding_rms": MAX_RELATIVE_EMBEDDING_RMS,
              "min_exported_snr_gain_db": MIN_EXPORT_SNR_GAIN_DB}
    write_json(args.out / "protocol.json", {
        "design": "Development replay. Each reference uses the retained waveform only when the acoustic proxy gates pass.",
        "references": refs, "contents": contents, "profiles": [TRAJECTORY, NAME], "policy": policy,
        "assets": {str(path): file_sha256(path) for path in files},
    })
    choices, candidate = [], []
    for u in refs:
        stamp = args.retention / u / "cleanup.json"
        meta = read(stamp)
        fitted = min(meta["trace"], key=lambda entry: entry["objective"])
        old = pairs[TRAJECTORY][u, contents[0]]
        noise_gain = meta["exported_snr_db"] - old["snr_db"]
        keep = fitted["embedding_drift"] <= MAX_RELATIVE_EMBEDDING_RMS ** 2 and noise_gain >= MIN_EXPORT_SNR_GAIN_DB
        picked = RETAINED if keep else TRAJECTORY
        root = args.retention if keep else args.parent
        if file_sha256(root / u / "defended.wav") != pairs[picked][u, contents[0]]["protected_original_sha256"]:
            raise ValueError(f"Selected waveform digest mismatch: {u}")
        choices.append({"utterance": u, "output": picked, "trace_sha256": file_sha256(stamp),
                        "relative_embedding_rms": fitted["embedding_drift"] ** .5, "snr_gain_db": noise_gain})
        for c in contents:
            candidate.append({**pairs[picked][u, c], "profile": NAME, "waveform_origin": picked})
    records = {TRAJECTORY: data[TRAJECTORY], NAME: candidate}
    output = args.out / "results.json"
    write_json(output, {"rows": records, "summary": {name: outcome(rows) for name, rows in records.items()},
                        "choices": choices})
    checks = selection(records, NAME)
    write_json(args.out / "selection.json", {"selected": NAME if all(checks.values()) else None,
                                             "checks": {NAME: checks}, "results_sha256": file_sha256(output)})


if __name__ == "__main__":
    main()
