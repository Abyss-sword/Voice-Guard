"""Verify a completed decoder cleanup and explain its paired score changes."""
import argparse
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_trajectory_study import audit, read
from vguard.metrics.staged import gates
from vguard.run_state import file_sha256, write_json


def verify(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Changed asset: {path}")


def diagnose(study, source_snapshot=None):
    protocol = read(study / "protocol.json")
    refs, contents = protocol["references"], protocol["contents"]
    *baselines, candidate = protocol["profiles"]
    comparisons = {base: audit(study, base) for base in baselines}
    for path, digest in protocol["assets"].items():
        asset = Path(path)
        if source_snapshot and asset.suffix == ".py" and (source_snapshot / asset.name).is_file():
            asset = source_snapshot / asset.name
        verify(asset, digest)

    rows = read(study / "results.json")["rows"]
    cache = read(study / "score-cache.json")
    texts = {u: (Path("data/VCTK22") / u.split("_")[0] / f"{u}.txt").read_text(encoding="utf-8").strip()
             for u in refs + contents}
    controls = {}
    for path in protocol["assets"]:
        if Path(path).name in ("development-results.json", "validation-results.json"):
            controls.update({(r["utterance"], r["content"]): r for r in read(Path(path))["rows"]
                             if r["profile"] == "lda_blend50"})

    def score(row, path):
        kind = "original" if path == "defended.wav" else "vc"
        reference = row["utterance"] if kind == "original" else row["content"]
        digest = row[f"protected_{kind}_sha256"]
        record = cache[digest + ":" + texts[reference]]
        if record["sha256"] != digest or record["reference"] != texts[reference]:
            raise ValueError(f"Mismatched score record: {reference}")
        return record

    for row in rows[candidate]:
        u, c = row["utterance"], row["content"]
        for path, field in (("defended.wav", "original"), (f"{c}.wav", "vc")):
            verify(study / u / path, row[f"protected_{field}_sha256"])
        control = controls[u, c]
        original, converted = score(row, "defended.wav"), score(row, f"{c}.wav")
        if control["clean_vc"]["sha256"] != row["clean_vc_sha256"] or row["gate"] != gates(
                u, control["original"], control["clean_vc"], original, converted):
            raise ValueError(f"Changed gates for {u}, {c}")
        if any(row["original_" + label] != original[field] for label, field in (
                ("mos", "mos_original"), ("wer", "wer_small_en"), ("cer", "cer_small_en"))):
            raise ValueError(f"Changed original score for {u}")

    def score_card(row):
        speaker = row["utterance"].split("_")[0]
        original = score(row, "defended.wav")
        converted = score(row, f"{row['content']}.wav")
        own_similarity = converted["similarities_ge2e"][speaker]
        return {
            "original": {k: original[k] for k in ("asv_ge2e", "mos_original", "wer_small_en")},
            "converted": {k: converted[k] for k in ("asv_ge2e", "mos_original", "wer_small_en")},
            "converted_own_margin": own_similarity - max(
                s for name, s in converted["similarities_ge2e"].items() if name != speaker),
        }

    def ecapa_margin(row):
        owner = row["utterance"].split("_")[0]
        similarities = score(row, f"{row['content']}.wav")["similarities_ecapa"]
        return similarities[owner] - max(value for name, value in similarities.items() if name != owner)

    indexed = {name: {(r["utterance"], r["content"]): r for r in records} for name, records in rows.items()}
    changes = {}
    for base, comparison in comparisons.items():
        for gate in ("full", "strict"):
            changes.setdefault(base, {})[gate] = {
                direction: [{"utterance": u, "content": c,
                             "before": score_card(indexed[base][u, c]),
                             "after": score_card(indexed[candidate][u, c])}
                            for u, c in comparison["overall"][gate][direction]]
                for direction in ("gained", "lost")
            }
    traces = {u: read(study / u / "cleanup.json") for u in refs}
    chosen, fallback, margins, checkpoint_checks = {}, [], {}, {}
    for u, trace in traces.items():
        row = indexed[candidate][u, contents[0]]
        if "selected_step" not in trace:
            chosen[u] = min(trace["trace"], key=lambda r: r["objective"])
            continue
        output = "output_margin_settings" in protocol
        settings = protocol["output_margin_settings" if output else "margin_settings"]

        # Older output traces stored each singleton margin in a one-element array.
        def scalars(values):
            return [float(v[0]) if isinstance(v, list) else float(v) for v in values]

        before = scalars(trace["initial_margins"])
        if output:
            expected_steps = list(range(settings["check_every"], settings["steps"] + 1, settings["check_every"]))
            if [s["step"] for s in trace["trace"]] != expected_steps:
                raise ValueError(f"Missing or unordered checkpoints: {u}")
            accepted = []
            diagnostic = Counter()
            for checkpoint in trace["trace"]:
                scores = scalars(checkpoint["margins"])
                if len(scores) != len(before) or not all(isfinite(v) for v in (*before, *scores)):
                    raise ValueError(f"Invalid proxy margins: {u}")
                failed = {
                    "worst_margin": max(scores) > max(before) - settings["target_margin_gain"] + 1e-7,
                    "path_regression": any(a-b > settings["max_path_regression"] + 1e-7
                                           for a, b in zip(scores, before)),
                    "snr": checkpoint["snr_gain_db"] < settings["snr_gain_db"] - .001,
                    "original_identity": (checkpoint["protected_similarity"] < 1 - settings["protected_similarity_loss"]
                                          or checkpoint["native_margin"] < trace["warm_native_margin"] - .005),
                    "spectral": checkpoint["spectral"] > trace["warm_spectral"] + settings["spectral_guard"],
                }
                diagnostics = [key for key, violated in failed.items() if violated]
                diagnostic.update(diagnostics)
                if bool(checkpoint["eligible"]) != (not diagnostics):
                    raise ValueError(f"Recorded checkpoint eligibility changed: {u}")
                if not diagnostics:
                    accepted.append((max(scores), checkpoint["step"]))
            expected_choice = min(accepted)[1] if accepted else None
            if trace["selected_step"] != expected_choice or trace["fallback"] != (expected_choice is None):
                raise ValueError(f"Checkpoint or fallback selection changed: {u}")
            checkpoint_checks[u] = {"eligible": len(accepted), "rejection_reasons": dict(diagnostic)}

        if trace["selected_step"] is None:
            fallback.append(u)
            warm = protocol["warm_start"]
            for c in contents:
                old, new = (indexed[p][u, c] for p in (warm, candidate))
                if {k: v for k, v in old.items() if k != "profile"} != {
                        k: v for k, v in new.items() if k != "profile"}:
                    raise ValueError(f"Fallback differs from warm start: {u}, {c}")
            continue
        step, = (s for s in trace["trace"] if s["step"] == trace["selected_step"])
        after = scalars(step["margins"])
        old_snr = indexed[protocol["warm_start"]][u, contents[0]]["snr_db"]
        if output:
            target_gain, path_limit, snr_gain = (settings[k] for k in (
                "target_margin_gain", "max_path_regression", "snr_gain_db"))
            quality_ok = (step["protected_similarity"] >= 1 - settings["protected_similarity_loss"]
                          and step["native_margin"] >= trace["warm_native_margin"] - .005
                          and step["spectral"] <= trace["warm_spectral"] + settings["spectral_guard"])
        else:
            target_gain, path_limit, snr_gain = (settings[k] for k in (
                "min_worst_margin_gain", "max_path_margin_regression", "min_snr_gain_db"))
            quality_ok = step["relative_spectral_error"] <= 1
        if (not step["eligible"] or max(before)-max(after) < target_gain - 1e-7
                or any(a-b > path_limit + 1e-7 for a, b in zip(after, before))
                or not quality_ok
                or row["snr_db"] - old_snr < snr_gain - .002):
            raise ValueError(f"Accepted waveform violated a frozen proxy limit: {u}")
        chosen[u], margins[u] = step, {"before": before, "after": after}
    transfer = {}
    if "margin_settings" in protocol or "output_margin_settings" in protocol:
        warm = protocol["warm_start"]
        for c in contents:
            shifts, ecapa = {}, {}
            for u in margins:
                old, new = (score_card(indexed[p][u, c])["converted_own_margin"] for p in (warm, candidate))
                shifts[u] = new - old
                if "output_margin_settings" in protocol:
                    old, new = (ecapa_margin(indexed[p][u, c]) for p in (warm, candidate))
                    ecapa[u] = new - old
            transfer[c] = {"pairs": len(shifts), "mean_own_margin_change": mean(shifts.values()) if shifts else None,
                           "toward_original_identity": sum(v > 0 for v in shifts.values()),
                           "shifts": shifts}
            if ecapa:
                transfer[c].update(ecapa_shifts=ecapa, ecapa_mean_change=mean(ecapa.values()),
                                   ecapa_toward_original_identity=sum(v > 0 for v in ecapa.values()))
    return {
        "candidate": candidate, "verified_candidate_waveforms": len(refs) * (1 + len(contents)),
        "score_cache_sha256": file_sha256(study / "score-cache.json"),
        "mean_clean_mos": mean(controls[u, contents[0]]["original"]["mos_original"] for u in refs),
        **({"spectral_consistency": {u: step["spectral"] for u, step in chosen.items()}}
           if "output_margin_settings" in protocol else
           {"relative_spectral_error": {u: step["relative_spectral_error"] for u, step in chosen.items()}}),
        **({"checkpoint_checks": checkpoint_checks} if checkpoint_checks else {}),
        "selected_steps": dict(sorted(Counter(s["step"] for s in chosen.values()).items())),
        **({"fallback_references": fallback, "training_margin_changes": margins,
            "evaluation_margin_transfer": transfer} if
           ("margin_settings" in protocol or "output_margin_settings" in protocol) else {}),
        "changes": changes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--source-snapshot", type=Path)
    args = parser.parse_args()
    write_json(args.study / "diagnostics.json", diagnose(args.study, args.source_snapshot))
