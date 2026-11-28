"""Paired AdaIN shaping and refinement studies with archived PCM16 inputs."""
import argparse
import json
from pathlib import Path
import shutil
from statistics import mean
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vguard.masking import MaskingProjection, generate_th, perturbation_psd
from vguard.metrics.mcd import mcd
from vguard.metrics.staged import StagedEvaluator, gates
from vguard.recovery import constrain_delta
from vguard.run_state import file_sha256, write_json
from vguard.vc.adainvc import convert, get_spectrograms, load_adainvc, normalize

PARENT = Path("docs/evidence/2026-11-09-discriminant-blend/protocol.json")
BASELINE = "lda_blend50"
CONVERSION = "conversion_domain"
APPENDIX = "appendix_constants"
CONDITIONED = "content_conditioned"
REFINEMENTS = (CONVERSION, APPENDIX, CONDITIONED)
TUNE_CONTENT = ("p225_002", "p231_003", "p232_004")
ENROLLMENT_INDICES = (0, 7, 14, 21)
# (low-band gain, high-band gain, high-band transition in Hz).
PROFILES = {
    "upper_reduced": (1., .50, 4000.),
    "mid_reduced": (.50, 1., 1800.),
    "upper_headroom": (1., 1.5, 4000.),
    "local_headroom": (1.35, 1.35, 4000.),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source(name):
    return Path("data/VCTK22") / name.split("_")[0] / (name + ".wav")


def shape(delta, sr, profile):
    lo, hi, center = PROFILES[profile]
    frequencies = np.fft.rfftfreq(len(delta), 1 / sr)
    ramp = np.clip((frequencies - center + 500) / 1000, 0, 1)
    shaped = np.fft.irfft(np.fft.rfft(delta) * (lo + (hi - lo) * ramp), n=len(delta))
    if profile == "local_headroom":
        # Fade the boost in/out around near-silent perturbation frames.
        smoothed = gaussian_filter1d(delta ** 2, sigma=sr * .02) ** .5
        gain = np.clip(smoothed / max(float(np.quantile(smoothed, .65)), 1e-8), 0, 1)
        shaped = delta + gain * (shaped - delta)
    return shaped.astype(np.float32)


def protected_wave(original, parent, sample_rate, pp, profile, refine=None, appendix=None):
    _, interval = librosa.effects.trim(original, top_db=pp["top_db"])
    begin, end = map(int, interval)
    crop = original[begin:end]
    p = {k: pp[k] for k in ("n_fft", "hop_length", "win_length")}
    theta, psd = generate_th(crop, sample_rate, **p)
    limit = theta if appendix is None else appendix(theta, sample_rate, pp["n_fft"])
    projector = MaskingProjection(limit, psd, **p, margin_db=0.)
    wave = original.copy()
    if refine is not None:
        altered, trace = refine(crop, parent[begin:end], projector, begin, end)
        wave[begin:end] = altered
    else:
        delta = torch.from_numpy(shape(parent[begin:end] - crop, sample_rate, profile))
        clean = torch.from_numpy(crop)
        with torch.no_grad():
            for _ in range(30):
                delta = constrain_delta(delta, clean, projector, 20., .1)
        wave[begin:end] += delta.numpy()
        trace = None
    # PCM16 is the actual diagnostic signal, including any rounding residue.
    return wave, (begin, end, theta, limit, psd, p), trace


def outcome(rows):
    refs = {row["utterance"]: row for row in rows}
    return {
        "references": len(refs), "pairs": len(rows),
        "full_num": sum(r["gate"]["paper_full_screen"] for r in rows),
        "full_den": sum(r["gate"]["clean_full_quality_ok"] for r in rows),
        "strict_num": sum(r["gate"]["strict_joint"] for r in rows),
        "strict_den": sum(r["gate"]["clean_identity_ok"] for r in rows),
        "passing_refs": sorted(u for u, r in refs.items() if r["gate"]["protected_quality_ok"]),
        "retained_identity": sum(r["original_identity_retained"] for r in refs.values()),
        "mos": mean(r["original_mos"] for r in refs.values()),
        "wer": mean(r["original_wer"] for r in refs.values()),
        "cer": mean(r["original_cer"] for r in refs.values()),
        "mcd_diagnostic": mean(r["mcd_diagnostic"] for r in refs.values()),
    }


def decision(summaries):
    base = summaries[BASELINE]
    accepted = []
    checks = {}
    for name in summaries:
        if name == BASELINE:
            continue
        result = summaries[name]
        checks[name] = {
            "joint_improved": result["full_num"] > base["full_num"],
            "strict_not_worse": result["strict_num"] >= base["strict_num"],
            "identity_not_worse": result["retained_identity"] >= base["retained_identity"],
            "preserve_passing_refs": set(base["passing_refs"]) <= set(result["passing_refs"]),
            "mos_within_0_05": result["mos"] >= base["mos"] - .05,
            "wer_within_0_005": result["wer"] <= base["wer"] + .005,
        }
        if all(checks[name].values()):
            accepted.append(name)
    chosen = max(accepted, key=lambda name: (
        summaries[name]["full_num"], summaries[name]["strict_num"], summaries[name]["mos"]
    ), default=None)
    return {"selected": chosen, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "replay"), required=True)
    parser.add_argument("--mode", choices=("band", "conversion", "appendix", "conditioned"), default="band")
    args = parser.parse_args()
    torch.set_num_threads(1)
    parent = read(PARENT)
    prior_split = "development" if args.split == "development" else "validation"
    root = Path(parent["output"])
    refs, contents = parent[prior_split], parent["evaluation_contents"]
    prior_results = root / (prior_split + "-results.json")
    prior = {(r["utterance"], r["content"]): r for r in read(prior_results)["rows"]
             if r["profile"] == BASELINE}
    assert len(prior) == len(refs) * len(contents)
    if args.split == "replay":
        picked = read(args.out / "selection.json")
        if picked["development_sha256"] != file_sha256(args.out / "development/results.json"):
            raise ValueError("Development results changed after selection")
        if picked["selected"] not in (*PROFILES, *REFINEMENTS):
            raise ValueError("No eligible profile for replay")
        profiles = [BASELINE, picked["selected"]]
    else:
        challengers = {"band": tuple(PROFILES), "conversion": (CONVERSION,),
                       "appendix": (CONVERSION, APPENDIX), "conditioned": (CONDITIONED,)}
        profiles = [BASELINE, *challengers[args.mode]]
    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=False)
    parent_sha = file_sha256(prior_results)
    protocol = {"source_results_sha256": parent_sha, "code_sha256": file_sha256(__file__),
                "parent_protocol_sha256": file_sha256(PARENT), "references": refs,
                "contents": contents, "profiles": profiles, "shape_profiles": PROFILES,
                "full_clean_gates": "GE2E / MOS >= 3 / small.en WER <= 0.10",
                "replay_known_data": args.split == "replay", "snr_floor_db": 20.,
                "plan": "Single global profile; fresh validation requires separate data."}
    appendix = None
    if APPENDIX in profiles:
        from tools.diagnose_masking_constants import constant_sensitivity
        appendix = constant_sensitivity
        protocol.update(appendix_constants_sha256=file_sha256("tools/diagnose_masking_constants.py"),
                        masking_source_sha256=file_sha256("vguard/masking.py"),
                        masking_comparison="Same converted-domain optimizer; only the mask limit differs."
                        " SNR20 and original-audio proxy caps are unchanged."
                        " The original-threshold excess remains reported for all profiles.")
    if any(profile in REFINEMENTS for profile in profiles):
        from vguard import conversion_domain_recovery as extension
        speaker_names = sorted(parent["target_map"])
        banks = [[sorted(Path("data/VCTK22", speaker).glob("*.wav"))[i]
                  for i in ENROLLMENT_INDICES] for speaker in speaker_names]
        protocol.update(fit_contents=list(TUNE_CONTENT),
                        extension_sha256=file_sha256(extension.__file__),
                        training_assets={p.as_posix(): file_sha256(p)
                                         for p in [*(source(c) for c in TUNE_CONTENT),
                                                   *(p for paths in banks for p in paths)]})
    write_json(out / "protocol.json", protocol)
    shutil.copyfile(root / "score-cache.json", out / "score-cache.json")
    evaluator = StagedEvaluator(out / "score-cache.json")
    model, config, attr = load_adainvc("checkpoints/adain-vc-official", "cuda")
    pp = config["preprocess"]
    if any(profile in REFINEMENTS for profile in profiles):
        from vguard.content_robust_recovery import ContentCTC
        from vguard.joint_recovery import SurrogateSpeaker

        def mel(path):
            value, _ = get_spectrograms(str(path), **pp)
            return torch.from_numpy(normalize(value, attr)).T[None].cuda()

        classifiers, fit_accuracy = {}, {}
        with torch.no_grad():
            content_features = [model.content_encoder(mel(source(c)))[0] for c in TUNE_CONTENT]
            enrollment = [[mel(path) for path in paths] for paths in banks]
            if set(profiles) & {CONVERSION, APPENDIX}:
                shared, acc = extension.fit_converted_classifier(model, enrollment, content_features)
                for name in set(profiles) & {CONVERSION, APPENDIX}:
                    classifiers[name], fit_accuracy[name] = shared, acc
            if CONDITIONED in profiles:
                classifiers[CONDITIONED], fit_accuracy[CONDITIONED] = extension.fit_content_classifiers(
                    model, enrollment, content_features)
        ctc = ContentCTC().cuda()
        surrogate = SurrogateSpeaker(evaluator.ecapa, pp["sample_rate"]).cuda()
        write_json(out / "enrollment.json", {"fit_accuracy": fit_accuracy,
            "size": len(banks) * len(banks[0]) * len(content_features)})
    rows = {profile: [] for profile in profiles}
    for utterance in refs:
        speaker = utterance.split("_")[0]
        original_path = root / "controls" / utterance / "original.wav"
        prior_path = root / prior_split / BASELINE / utterance / "defended.wav"
        original, sr = sf.read(original_path, dtype="float32")
        parent_wave, parent_sr = sf.read(prior_path, dtype="float32")
        example = prior[utterance, contents[0]]
        if (parent_sr != sr or len(original) != len(parent_wave) or
                file_sha256(original_path) != example["original"]["sha256"] or
                file_sha256(prior_path) != example["defended"]["sha256"]):
            raise ValueError(f"Archived evidence changed: {utterance}")
        for profile in profiles:
            job = out / profile / utterance
            job.mkdir(parents=True)
            defended_path = job / "defended.wav"
            if profile == BASELINE:
                defended_path, exported, score = prior_path, parent_wave, example["defended"]
                mask_exceedance = example["mask_exceed_fraction"]
                applied_mask_exceedance = mask_exceedance
            else:
                def refine(crop, initial, projector, begin, end):
                    full = torch.from_numpy(original).cuda()

                    def restore(wave):
                        return torch.cat((full[:begin], wave, full[end:]))

                    return extension.refine_converted_margin(
                        model, crop, initial, restore, attr, pp, projector.cuda(), classifiers[profile],
                        speaker_names.index(speaker), content_features, ctc,
                        source(utterance).with_suffix(".txt").read_text().strip(), surrogate)

                result, (begin, end, theta, limit, psd, params), trace = protected_wave(
                    original, parent_wave, sr, pp, profile,
                    refine=refine if profile in REFINEMENTS else None,
                    appendix=appendix if profile == APPENDIX else None)
                if trace is not None:
                    write_json(job / "optimization.json", trace)
                sf.write(defended_path, result, sr, subtype="PCM_16")
                exported, _ = sf.read(defended_path, dtype="float32")
                score = evaluator.score(defended_path, source(utterance).with_suffix(".txt").read_text().strip())
                density = perturbation_psd((exported - original)[begin:end], psd_max=psd, **params)
                mask_exceedance = float(np.mean(density.T > theta))
                applied_mask_exceedance = float(np.mean(density.T > limit))
            noise = float(np.mean((exported - original)**2))
            snr = float(10 * np.log10(np.mean(original**2) / max(noise, 1e-20)))
            distortion = mcd(original, exported, sr, use_dtw=False)
            for content in contents:
                archived = prior[utterance, content]
                clean = archived["clean_vc"]
                if profile == BASELINE:
                    converted = archived["protected_vc"]
                else:
                    content_path = source(content)
                    conversion_path = job / (content + ".wav")
                    convert(model, config, attr, str(content_path), str(defended_path), str(conversion_path), "cuda")
                    converted = evaluator.score(conversion_path, content_path.with_suffix(".txt").read_text().strip())
                rows[profile].append({"utterance": utterance, "content": content,
                    "gate": gates(utterance, archived["original"], clean, score, converted),
                    "original_identity_retained": score["asv_ge2e"] == speaker,
                    "original_mos": score["mos_original"], "original_wer": score["wer_small_en"],
                    "original_cer": score["cer_small_en"], "protected_vc_sha256": converted["sha256"],
                    "protected_original_sha256": score["sha256"], "snr_db": snr,
                    "mask_exceed_fraction": mask_exceedance,
                    "applied_mask_exceed_fraction": applied_mask_exceedance,
                    "mcd_diagnostic": distortion})
        write_json(out / "results.json", {"rows": rows, "summary": {k: outcome(v) for k, v in rows.items()}})
        print(f"{utterance}: {len(rows[BASELINE])}/{len(refs) * len(contents)} pairs per profile", flush=True)
    if args.split == "development":
        result = decision({k: outcome(v) for k, v in rows.items()})
        result["development_sha256"] = file_sha256(out / "results.json")
        write_json(args.out / "selection.json", result)


if __name__ == "__main__":
    main()
