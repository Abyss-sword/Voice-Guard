"""Score one frozen development winner against a fresh AdaIN blend50 baseline."""

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import sys

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_quality_band_study import (
    APPENDIX, BASELINE, CONDITIONED, ENROLLMENT_INDICES, PARENT, PROFILES, REFINEMENTS, TUNE_CONTENT,
    outcome, protected_wave, read, source,
)
from scripts.run_trajectory_study import NAME as TRAJECTORY
from scripts.run_quality_band_study import decision
from vguard.trajectory_recovery import restore_trajectory
from tools.diagnose_masking_constants import constant_sensitivity
from vguard.audio import load_audio, restore_protected_crop
from vguard.content_robust_recovery import ContentCTC
from vguard.conversion_domain_recovery import fit_content_classifiers, fit_converted_classifier, refine_converted_margin
from vguard.discriminant_recovery import EnrollmentDiscriminant, acceptable, export_checks, refine_discriminant
from vguard.joint_recovery import SurrogateSpeaker
from vguard.masking import generate_th, perturbation_psd
from vguard.metrics.mcd import mcd
from vguard.metrics.staged import StagedEvaluator, gates
from vguard.run_state import file_sha256, utterance_seed, write_json
from vguard.staged_recovery import staged_recover
from vguard.vc.adainvc import convert, get_spectrograms, load_adainvc, normalize


def verified(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Frozen input changed: {path}")


def seeded(protocol, name):
    seed = utterance_seed(protocol["seed"], name)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def candidate_name(development):
    selection = read(development / "selection.json")
    if "results_sha256" in selection:
        source_path = development / "results.json"
        verified(source_path, selection["results_sha256"])
        protocol = read(development / "protocol.json")
        pairs = {(u, c) for u in protocol["references"] for c in protocol["contents"]}
        data = read(source_path)["rows"]
        if set(data) != {BASELINE, TRAJECTORY}:
            raise ValueError("Unexpected trajectory study profiles")
        for rows in data.values():
            if len(rows) != len(pairs) or {(r["utterance"], r["content"]) for r in rows} != pairs:
                raise ValueError("Incomplete trajectory study")
        checked = decision({k: outcome(rows) for k, rows in data.items()})
        if (selection["selected"] != TRAJECTORY or checked["selected"] != TRAJECTORY
                or selection["checks"] != checked["checks"]):
            raise ValueError("No eligible trajectory winner")
        return TRAJECTORY
    verified(development / "development/results.json", selection["development_sha256"])
    candidate = selection["selected"]
    if (candidate not in (*PROFILES, *REFINEMENTS)
            or not all(selection["checks"][candidate].values())):
        raise ValueError("A frozen development winner is required")
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Cloud development study root")
    parser.add_argument("--clean-controls", type=Path, required=True, help="Completed fresh control run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop-if-impossible", action="store_true",
                        help="Stop only if even perfect remaining cases cannot reach a paper endpoint")
    parser.add_argument("--check-clean-id-errors", action="store_true",
                        help="Negative diagnostic only: evaluate targets misidentified before protection")
    args = parser.parse_args()
    candidate = candidate_name(args.study)
    torch.set_num_threads(1)
    parent = read(PARENT)
    study_protocol = args.study / ("protocol.json" if candidate == TRAJECTORY else "development/protocol.json")
    development = read(study_protocol)
    if candidate == TRAJECTORY:
        for path, digest in development["assets"].items():
            verified(path, digest)
    else:
        verified(PARENT, development["parent_protocol_sha256"])
        verified("scripts/run_quality_band_study.py", development["code_sha256"])
    if candidate in REFINEMENTS:
        verified("vguard/conversion_domain_recovery.py", development["extension_sha256"])
        for name, digest in development["training_assets"].items():
            verified(name, digest)
    if candidate == APPENDIX:
        verified("tools/diagnose_masking_constants.py", development["appendix_constants_sha256"])
        verified("vguard/masking.py", development["masking_source_sha256"])
    clean_protocol = read(args.clean_controls / "protocol.json")
    clean_results = read(args.clean_controls / "results.json")
    refs, contents = clean_protocol["references"], clean_protocol["contents"]
    if set(refs) & set(parent["development"] + parent["validation"]):
        raise ValueError("Fresh validation overlaps prior target audio")
    expected = {(u, c) for u in refs for c in contents}
    controls = {(row["utterance"], row["content"]): row["score"] for row in clean_results["rows"]}
    if controls.keys() != expected or len(controls) != len(clean_results["rows"]):
        raise ValueError("Incomplete or duplicate controls")
    passed_controls = sum(row["clean_full_quality_ok"] for row in clean_results["rows"])
    if passed_controls < 60:
        raise ValueError(f"Fresh protocol requires at least 60 eligible pairs; observed {passed_controls}")
    for name, digest in clean_protocol["assets"].items():
        verified(name, digest)
    assets = sorted({Path(__file__), PARENT, args.study / "selection.json",
                     study_protocol, args.clean_controls / "protocol.json",
                     args.clean_controls / "results.json", Path(parent["native_target_bank"]),
                     Path(parent["discriminant_bank"]), Path("scripts/run_quality_band_study.py"),
                     Path("vguard/conversion_domain_recovery.py"), Path("vguard/discriminant_recovery.py"),
                     Path("vguard/staged_recovery.py"), Path("tools/diagnose_masking_constants.py")})
    frozen = {"candidate": candidate, "references": refs, "contents": contents,
              "stop_if_impossible": args.stop_if_impossible,
              "clean_identity_counterexample_only": args.check_clean_id_errors,
              "endpoints": {"full": .8006, "mos": 4.07, "wer": .0784, "cer": .0305,
                            "identity": .9917, "minimum_full_pairs": 60},
              "assets": {str(path): file_sha256(path) for path in assets}}
    manifest = args.out / "protocol.json"
    if manifest.exists():
        if read(manifest) != frozen:
            raise ValueError("Cannot resume a different validation protocol")
    else:
        write_json(manifest, frozen)
    cache = args.out / "score-cache.json"
    if not cache.exists():
        shutil.copyfile(args.clean_controls / "score-cache.json", cache)
    evaluator = StagedEvaluator(cache)
    model, config, attr = load_adainvc("checkpoints/adain-vc-official", "cuda")
    pp = config["preprocess"]
    sr = pp["sample_rate"]
    p = {k: pp[k] for k in ("n_fft", "hop_length", "win_length")}
    ctc = ContentCTC().cuda()
    surrogate = SurrogateSpeaker(evaluator.ecapa, sr).cuda()
    with np.load(parent["discriminant_bank"]) as bank:
        discriminator = EnrollmentDiscriminant({k: bank[k] for k in ("center", "weight", "bias")}).cuda()
        discriminant_names = list(bank["names"])
    with np.load(parent["native_target_bank"]) as bank:
        target_names, exemplars = list(bank["names"]), bank["exemplars"].copy()

    def mel(path):
        value, _ = get_spectrograms(str(path), **pp)
        return torch.from_numpy(normalize(value, attr)).T[None].cuda()

    baseline_mels = [mel(source(u)) for u in parent["baseline_optimization_contents"]]
    refinement_mels = [mel(source(u)) for u in parent["optimization_contents"]]
    speaker_names = sorted(parent["target_map"])
    if candidate in REFINEMENTS:
        with torch.no_grad():
            training = [model.content_encoder(mel(source(u)))[0] for u in TUNE_CONTENT]
            enrolled = [sorted(source(s + "_000").parent.glob("*.wav")) for s in speaker_names]
            fit = fit_content_classifiers if candidate == CONDITIONED else fit_converted_classifier
            classifier, _ = fit(model, [[mel(bank[i]) for i in ENROLLMENT_INDICES]
                                        for bank in enrolled], training)
    options = {k: v for k, v in parent["baseline"].items() if k != "name"}
    blend = next(row for row in parent["profiles"] if row["name"] == BASELINE)
    text = {u: source(u).with_suffix(".txt").read_text(encoding="utf-8").strip() for u in refs + contents}
    rows = {BASELINE: [], candidate: []}
    execution_order = [u for u in refs if not args.check_clean_id_errors or
                       clean_results["originals"][u]["asv_ge2e"] != u.split("_")[0]]
    for u in execution_order:
        job = args.out / u
        receipt = job / "pair-results.json"
        control_path = args.clean_controls / "controls" / u / "original.wav"
        original = clean_results["originals"][u]
        verified(control_path, original["sha256"])
        for c in contents:
            verified(control_path.with_name(c + ".wav"), controls[u, c]["sha256"])
        if receipt.exists():
            saved = read(receipt)
            for name in rows:
                batch = saved[name]
                if [(r["utterance"], r["content"]) for r in batch] != [(u, c) for c in contents]:
                    raise ValueError(f"Invalid completed rows: {receipt}")
                for row in batch:
                    verified(job / name / "defended.wav", row["protected_original_sha256"])
                    verified(job / name / (row["content"] + ".wav"), row["protected_vc_sha256"])
                rows[name].extend(batch)
            continue
        speaker = u.split("_")[0]
        own = discriminant_names.index(speaker)
        original_wave, _ = sf.read(control_path, dtype="float32")
        full = load_audio(source(u), sr)
        crop, interval = librosa.effects.trim(full, top_db=pp["top_db"])
        begin, end = map(int, interval)
        theta, psd = generate_th(crop, sr, **p)
        job.mkdir(parents=True, exist_ok=True)
        start_path = job / "native.wav"
        seeded(parent, u + ":baseline")
        native, details = staged_recover(model, crop,
            exemplars[target_names.index(parent["target_map"][speaker])],
            baseline_mels, theta, psd, attr, pp, **options)
        sf.write(start_path, restore_protected_crop(full, crop, native, begin, end), sr, subtype="PCM_16")
        start, _ = sf.read(start_path, dtype="float32")
        seeded(parent, u + ":refinement")
        proposal, meta = refine_discriminant(model, crop, start[begin:end], theta, psd, attr, pp,
            discriminator, own, refinement_mels, ctc, text[u], full, interval, surrogate,
            snr_db=blend["snr_db"], mask_relax_db=blend["mask_relax_db"], **parent["refinement"])
        rounded = restore_protected_crop(full, crop, proposal, begin, end)
        rounded = np.floor(rounded * 32768).clip(-32768, 32767) / 32768
        base_path = job / BASELINE / "defended.wav"
        base_path.parent.mkdir(exist_ok=True)
        sf.write(base_path, start + blend["blend"] * (rounded - start), sr, subtype="PCM_16")
        base, _ = sf.read(base_path, dtype="float32")
        checks = export_checks(model, crop, base[begin:end], full, interval, attr, pp,
            discriminator, own, refinement_mels, ctc, text[u], surrogate)
        fallback = not (acceptable(checks, meta["proxy_caps"])
                        and checks["defense"] <= meta["baseline_proxy_checks"]["defense"] + .0001)
        if fallback:
            shutil.copyfile(start_path, base_path)
            base = start
        write_json(job / "baseline-optimization.json", {"warm_start": details, "blend": meta,
                                                       "export_checks": checks, "fallback": fallback})

        def refine(crop, initial, projector, begin, end):
            context = torch.from_numpy(original_wave).cuda()

            def restore(wave):
                return torch.cat((context[:begin], wave, context[end:]))

            return refine_converted_margin(model, crop, initial, restore, attr, pp, projector,
                classifier, speaker_names.index(speaker), training, ctc, text[u], surrogate)

        if candidate == TRAJECTORY:
            refined, trace = restore_trajectory(model, original_wave, base, pp, attr)
            a, b = trace["original_crop"]
            params = p
            original_mask, clean_psd = generate_th(original_wave[a:b], sr, **params)
            limit = original_mask
        else:
            refined, (a, b, original_mask, limit, clean_psd, params), trace = protected_wave(
                original_wave, base, sr, pp, candidate,
                refine=refine if candidate in REFINEMENTS else None,
                appendix=constant_sensitivity if candidate == APPENDIX else None)
        path = job / candidate / "defended.wav"
        path.parent.mkdir(exist_ok=True)
        sf.write(path, refined, sr, subtype="PCM_16")
        if trace is not None:
            write_json(job / "candidate-optimization.json", trace)
        completed = {}
        for name in rows:
            protected_path = job / name / "defended.wav"
            protected, _ = sf.read(protected_path, dtype="float32")
            score = evaluator.score(protected_path, text[u])
            noise = protected - original_wave
            snr = float(10 * np.log10(np.mean(original_wave ** 2) / max(float(np.mean(noise ** 2)), 1e-20)))
            density = perturbation_psd(noise[a:b], psd_max=clean_psd, **params).T
            distortion = mcd(original_wave, protected, sr, use_dtw=False)
            batch = []
            for c in contents:
                wav = protected_path.with_name(c + ".wav")
                convert(model, config, attr, str(source(c)), str(protected_path), str(wav), "cuda")
                converted = evaluator.score(wav, text[c])
                batch.append({
                    "utterance": u, "content": c, "gate": gates(u, original, controls[u, c], score, converted),
                    "original_identity_retained": score["asv_ge2e"] == speaker,
                    "original_mos": score["mos_original"], "original_wer": score["wer_small_en"],
                    "original_cer": score["cer_small_en"], "snr_db": snr, "mcd_diagnostic": distortion,
                    "protected_original_sha256": score["sha256"], "protected_vc_sha256": converted["sha256"],
                    "mask_exceed_fraction": float(np.mean(density > original_mask)),
                    "applied_mask_exceed_fraction": float(np.mean(density > (limit if name == candidate else original_mask))),
                })
            completed[name] = batch
            rows[name].extend(batch)
        write_json(receipt, completed)
        print(f"{u}: {len(rows[BASELINE])}/{len(expected)} pairs per method", flush=True)
        if args.stop_if_impossible:
            summary = outcome(rows[candidate])
            seen = summary["references"]
            unmet = []
            max_full = passed_controls - (summary["full_den"] - summary["full_num"])
            max_identity = len(refs) - (seen - summary["retained_identity"])
            endpoints = frozen["endpoints"]
            if max_full < math.ceil(passed_controls * endpoints["full"]):
                unmet.append("full")
            if max_identity < math.ceil(len(refs) * endpoints["identity"]):
                unmet.append("identity")
            if unmet and seen < len(refs):
                write_json(args.out / "futility.json", {
                    "state": "paper_endpoints_impossible_on_frozen_cohort",
                    "seen_refs": seen, "total_refs": len(refs), "total_eligible": passed_controls,
                    "upper_full_numerator": max_full, "upper_identity_numerator": max_identity,
                    "unreachable": unmet, "observed_only": {n: outcome(v) for n, v in rows.items()},
                    "protocol_sha256": file_sha256(manifest),
                })
                print("Frozen endpoint mathematically impossible: " + ", ".join(unmet), flush=True)
                return
    if args.check_clean_id_errors:
        failed = {r["utterance"] for r in rows[candidate] if not r["original_identity_retained"]}
        write_json(args.out / "identity-diagnostic.json", {
            "selection": "All clean reference identity errors; not representative of full cohort",
            "tested": execution_order, "failed": sorted(failed),
            "upper_identity_numerator": len(refs) - len(failed), "denominator": len(refs),
            "selection_sha256": file_sha256(args.study / "selection.json"),
            "protocol_sha256": file_sha256(manifest),
        })
        return
    summaries = {name: outcome(data) for name, data in rows.items()}
    base, result = summaries[BASELINE], summaries[candidate]
    if result["full_den"] != base["full_den"] or result["full_den"] != passed_controls:
        raise ValueError("Validation no longer matches the frozen clean coverage")
    target = frozen["endpoints"]
    endpoints = {
        "full": result["full_num"] / result["full_den"] >= target["full"],
        "mos": result["mos"] >= target["mos"],
        "wer": result["wer"] <= target["wer"],
        "cer": result["cer"] <= target["cer"],
        "identity": result["retained_identity"] / result["references"] >= target["identity"],
        "paired_improvement": result["full_num"] > base["full_num"],
        "strict_not_worse": result["strict_num"] >= base["strict_num"],
    }
    write_json(args.out / "results.json", {"rows": rows, "summary": summaries, "threshold_checks": endpoints})


if __name__ == "__main__":
    main()
