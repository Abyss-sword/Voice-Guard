"""Verify complete paired studies and summarize clean conversion coverage."""

import argparse
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vguard.run_state import file_sha256, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def index_pairs(rows, expected):
    pairs = {(row["utterance"], row["content"]): row for row in rows}
    if len(pairs) != len(rows) or pairs.keys() != expected:
        raise ValueError("Missing, unexpected or duplicate pairs")
    return pairs


def compare(directory):
    protocol = read(directory / "protocol.json")
    selection = read(directory / "selection.json")
    source = directory / "results.json"
    if selection["development_sha256"] != file_sha256(source):
        raise ValueError(f"Results do not match frozen selection: {directory}")
    data = read(source)
    expected = {(u, c) for u in protocol["references"] for c in protocol["contents"]}
    if set(data["rows"]) != set(protocol["profiles"]):
        raise ValueError(f"Unexpected profile set: {directory}")
    indexed = {name: index_pairs(rows, expected) for name, rows in data["rows"].items()}
    baseline = indexed["lda_blend50"]
    report = {}
    for name, pairs in indexed.items():
        rows = list(pairs.values())
        originals = {row["utterance"]: row for row in rows}
        for row in rows:
            if row["protected_original_sha256"] != originals[row["utterance"]]["protected_original_sha256"]:
                raise ValueError(f"Reference waveform varies with content: {name}")
        detail = {"pairs": len(rows), "targets": len(originals)}
        for short, success, clean in (("full", "paper_full_screen", "clean_full_quality_ok"),
                                      ("strict", "strict_joint", "clean_identity_ok")):
            eligible = {key for key in expected if baseline[key]["gate"][clean]}
            if eligible != {key for key in expected if pairs[key]["gate"][clean]}:
                raise ValueError(f"Mismatched clean gate for {name}: {short}")
            before = {key for key in eligible if baseline[key]["gate"][success]}
            after = {key for key in eligible if pairs[key]["gate"][success]}
            if any(row["gate"][success] and not row["gate"][clean] for row in rows):
                raise ValueError(f"Ineligible success for {name}: {short}")
            detail[short] = {"numerator": len(after), "denominator": len(eligible),
                             "gained": sorted(after - before), "lost": sorted(before - after)}
        detail.update(
            original_identity=sum(row["original_identity_retained"] for row in originals.values()),
            original_quality=sum(row["gate"]["protected_quality_ok"] for row in originals.values()),
            mos=mean(row["original_mos"] for row in originals.values()),
            wer=mean(row["original_wer"] for row in originals.values()),
            cer=mean(row["original_cer"] for row in originals.values()),
            snr_min_db=min(row["snr_db"] for row in originals.values()),
            original_mask_exceed_mean=mean(row["mask_exceed_fraction"] for row in originals.values()),
            applied_mask_exceed_mean=mean(row.get("applied_mask_exceed_fraction",
                                                 row["mask_exceed_fraction"]) for row in originals.values()),
        )
        report[name] = detail
    base = report["lda_blend50"]
    original_pass = {key for key, row in baseline.items() if row["gate"]["protected_quality_ok"]}
    eligible_profiles = []
    for name, detail in report.items():
        if name == "lda_blend50":
            continue
        checks = {
            "joint_improved": detail["full"]["numerator"] > base["full"]["numerator"],
            "strict_not_worse": detail["strict"]["numerator"] >= base["strict"]["numerator"],
            "identity_not_worse": detail["original_identity"] >= base["original_identity"],
            "preserve_passing_refs": all(indexed[name][key]["gate"]["protected_quality_ok"]
                                         for key in original_pass),
            "mos_within_0_05": detail["mos"] >= base["mos"] - .05,
            "wer_within_0_005": detail["wer"] <= base["wer"] + .005,
        }
        if checks != selection["checks"][name]:
            raise ValueError(f"Selection checks do not match the score rows: {directory}/{name}")
        if all(checks.values()):
            eligible_profiles.append(name)
    selected = max(eligible_profiles, key=lambda name: (
        report[name]["full"]["numerator"], report[name]["strict"]["numerator"], report[name]["mos"],
    ), default=None)
    if selected != selection["selected"]:
        raise ValueError(f"Selection does not follow the development rule: {directory}")
    return {"results_sha256": file_sha256(source), "selected": selected, "profiles": report}


def clean(directory, model):
    protocol = read(directory / "protocol.json")
    source = directory / "results.json"
    rows = read(source)["rows"]
    refs = protocol.get("references", protocol.get("refs"))
    contents = protocol["contents"]
    expected = {(u, c) for u in refs for c in contents}
    index_pairs(rows, expected)
    if model == "adain":
        tests = ("identity_ok", "mos_ok", "wer_ok")
        failures = {key: sum(not row[key] for row in rows) for key in tests}
        if any(row["clean_full_quality_ok"] != all(row[key] for key in tests) for row in rows):
            raise ValueError("Inconsistent AdaIN control gates")
    else:
        failures = {
            "identity_ok": sum(not row["ge2e_identity_ok"] for row in rows),
            "mos_ok": sum(row["mos"] < 3 for row in rows),
            "wer_ok": sum(row["wer_small_en"] > .10 for row in rows),
        }
        if any(row["clean_full_quality_ok"] !=
               (row["ge2e_identity_ok"] and row["mos"] >= 3 and row["wer_small_en"] <= .10) for row in rows):
            raise ValueError("Inconsistent VQMIVC control gates")
    return {
        "results_sha256": file_sha256(source),
        "clean_only": True, "pairs": len(rows), "targets": len(refs),
        "full_clean_coverage": sum(row["clean_full_quality_ok"] for row in rows),
        "failures_nonexclusive": failures,
        "full_clean_by_content": {c: sum(row["clean_full_quality_ok"] for row in rows if row["content"] == c)
                                  for c in contents},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    comparisons = {name: compare(args.evidence / name)
                   for name in ("band", "conversion", "appendix", "conditioned") if (args.evidence / name).is_dir()}
    controls = {name: clean(args.evidence / name, model)
                for name, model in (("vqmivc", "vqmivc"), ("adain-clean", "adain"))
                if (args.evidence / name).is_dir()}
    write_json(args.out, {"comparisons": comparisons, "controls": controls})


if __name__ == "__main__":
    main()
