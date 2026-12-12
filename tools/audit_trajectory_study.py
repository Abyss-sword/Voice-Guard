"""Audit frozen controls, per-reference measurements, and paired outcomes."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vguard.run_state import file_sha256, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(study, baseline=None):
    protocol, selected = (read(study / f"{name}.json") for name in ("protocol", "selection"))
    data = read(study / "results.json")
    if file_sha256(study / "results.json") != selected["results_sha256"]:
        raise ValueError("Selection and results do not match")
    expected = {(u, c) for u in protocol["references"] for c in protocol["contents"]}
    def index(name):
        rows = data["rows"][name]
        pairs = {(r["utterance"], r["content"]): r for r in rows}
        if pairs.keys() != expected or len(rows) != len(expected):
            raise ValueError(f"Missing or duplicated pairs: {name}")
        return pairs
    *baselines, candidate = protocol["profiles"]
    baseline = baseline or baselines[0]
    if baseline not in baselines:
        raise ValueError(f"Unknown comparison baseline: {baseline}")
    old, new = index(baseline), index(candidate)
    for key in expected:
        a, b = old[key], new[key]
        if a["clean_vc_sha256"] != b["clean_vc_sha256"] or any(
                a["gate"][g] != b["gate"][g] for g in ("clean_full_quality_ok", "clean_identity_ok")):
            raise ValueError("Unmatched clean controls")

    def summarize(keys):
        result = {}
        for name, gate, screen in (("full", "paper_full_screen", "clean_full_quality_ok"),
                                   ("strict", "strict_joint", "clean_identity_ok")):
            eligible = {k for k in keys if old[k]["gate"][screen]}
            before, after = ({k for k in keys if pairs[k]["gate"][gate]} for pairs in (old, new))
            if not (before | after) <= eligible:
                raise ValueError("Unexpected success outside clean denominator")
            result[name] = {"old": len(before), "new": len(after), "den": len(eligible),
                            "gained": sorted(after-before), "lost": sorted(before-after)}
        refs = sorted({k[0] for k in keys})
        result["references"] = len(refs)
        s = []
        for pairs in (old, new):
            unique = [pairs[u, protocol["contents"][0]] for u in refs]
            s.append({key: mean(r[key] for r in unique) for key in (
                "original_mos", "original_wer", "original_cer", "snr_db", "mcd_diagnostic")})
            s[-1].update(identity=sum(r["original_identity_retained"] for r in unique),
                         quality=sum(r["gate"]["protected_quality_ok"] for r in unique))
        result["baseline"], result["candidate"] = s
        return result

    return {"selected": selected["selected"], "checks": selected["checks"], "overall": summarize(expected),
            "per_observed_cohort": {split: summarize({k for k in expected if old[k]["cohort"] == split})
                                    for split in ("development", "validation")},
            "minimum_full_wave_snr_gain_db": min(new[k]["snr_db"]-old[k]["snr_db"] for k in expected)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--baseline", help="Compare with this frozen baseline")
    args = parser.parse_args()
    out = "audit.json" if args.baseline is None else f"audit-{args.baseline}.json"
    write_json(args.study / out, audit(args.study, args.baseline))
