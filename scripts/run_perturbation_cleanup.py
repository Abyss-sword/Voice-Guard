"""Run a fixed perturbation cleanup against the archived trajectory outputs."""
import argparse
from pathlib import Path
import shutil
import sys
from statistics import mean

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_quality_band_study import BASELINE, PARENT, outcome, read, source
from scripts.run_trajectory_study import NAME as TRAJECTORY
from vguard.converted_feature_cleanup import PROFILES as DECODER_PROFILES, converted_cleanup
from vguard.decoded_margin_recovery import (CONTENTS as MARGIN_CONTENT, ENROLLMENT_INDICES,
                                          PROFILE as MARGIN, SETTINGS as MARGIN_SETTINGS,
                                          converted_prototypes, margin_cleanup)
from vguard.output_margin_recovery import (CONTENTS as OUTPUT_CONTENT, PROFILE as OUTPUT_MARGIN,
                                         RAW_PROFILE, RAW_SETTINGS,
                                         SETTINGS as OUTPUT_SETTINGS, output_margin_recovery)
from vguard.decoder_spectral_cleanup import PROFILE as SPECTRAL, SETTINGS as SPECTRAL_SETTINGS, WARM_START, spectral_cleanup
from vguard.embedding_retention import blend_retaining_embedding, retain_embedding
from vguard.metrics.mcd import mcd
from vguard.metrics.staged import StagedEvaluator, gates
from vguard.perturbation_cleanup import clean_perturbation
from vguard.run_state import file_sha256, write_json
from vguard.vc.adainvc import convert, get_spectrograms, load_adainvc, normalize

NAME = "local_power_cleanup"
RETAINED = "embedding_retention"
BLEND = "constrained_cleanup_blend"
DECODER_CONTENT = ("p225_002", "p231_003", "p232_004")


def key(row):
    return row["utterance"], row["content"]


def selection(rows, name, baseline=TRAJECTORY):
    prior = outcome(rows[baseline])
    candidate = outcome(rows[name])
    return {
        "joint_not_worse": candidate["full_num"] >= prior["full_num"],
        "strict_not_worse": candidate["strict_num"] >= prior["strict_num"],
        "identity_not_worse": candidate["retained_identity"] >= prior["retained_identity"],
        "preserve_passing_refs": set(prior["passing_refs"]) <= set(candidate["passing_refs"]),
        "wer_not_worse": candidate["wer"] <= prior["wer"],
        "cer_not_worse": candidate["cer"] <= prior["cer"],
        "mean_mos_gain_at_least_0_01": candidate["mos"] >= prior["mos"] + .01,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--retain-embedding", action="store_true")
    mode.add_argument("--blend-from-retention", type=Path)
    mode.add_argument("--decoder-profile", choices=(*DECODER_PROFILES, SPECTRAL, MARGIN, OUTPUT_MARGIN, RAW_PROFILE))
    args = p.parse_args()
    name = args.decoder_profile or (BLEND if args.blend_from_retention else RETAINED if args.retain_embedding else NAME)
    spectral = name == SPECTRAL
    margin = name == MARGIN
    output_margin = name in (OUTPUT_MARGIN, RAW_PROFILE)
    output_settings = RAW_SETTINGS if name == RAW_PROFILE else OUTPUT_SETTINGS
    extended = spectral or margin or output_margin
    train_contents = OUTPUT_CONTENT if output_margin else MARGIN_CONTENT if margin else DECODER_CONTENT
    warm = WARM_START if extended else TRAJECTORY
    torch.set_num_threads(1)
    archived = read(args.parent / "protocol.json")
    refs, contents = archived["references"], archived["contents"]
    result_path = args.parent / "results.json"
    if file_sha256(result_path) != read(args.parent / "selection.json")["results_sha256"]:
        raise ValueError("Parent results changed after selection")
    original_rows = read(result_path)["rows"]
    prior = {key(row): row for row in original_rows[TRAJECTORY]}
    starting = {key(row): row for row in original_rows[warm]}
    archive = Path(read(PARENT)["output"])
    sources = [archive / (split + "-results.json") for split in ("development", "validation")]
    controls = {key(row): row for path in sources for row in read(path)["rows"] if row["profile"] == BASELINE}
    expected = {(u, c) for u in refs for c in contents}
    if controls.keys() != expected or prior.keys() != expected or len(prior) != len(original_rows[TRAJECTORY]):
        raise ValueError("Incomplete or duplicated archived pairs")
    if starting.keys() != expected or len(starting) != len(original_rows[warm]):
        raise ValueError("Incomplete or duplicated warm-start pairs")
    if extended and archived["profiles"] != [TRAJECTORY, WARM_START]:
        raise ValueError("Refinement requires the archived decoder extension")
    args.out.mkdir(parents=True, exist_ok=False)
    files = [result_path, args.parent / "protocol.json", PARENT, *sources,
             Path(__file__), Path("vguard/perturbation_cleanup.py")]
    if args.retain_embedding or args.blend_from_retention:
        files.append(Path("vguard/embedding_retention.py"))
    if args.decoder_profile:
        files.extend([Path("vguard/converted_feature_cleanup.py"), Path("vguard/metrics/staged.py"),
                      Path("outputs/paper_quality/ge2e-registry.npz"), Path("outputs/registry.npz"),
                      Path("checkpoints/mosnet-original/cnn_blstm.h5"),
                      *(source(u) for u in train_contents),
                      *(source(u) for u in contents),
                      *(source(u).with_suffix(".txt") for u in refs + contents)])
    comparisons = [TRAJECTORY]
    if extended:
        comparisons.append(WARM_START)
        files.extend([args.parent / "selection.json", Path("vguard/decoder_spectral_cleanup.py"),
                      *Path("checkpoints/adain-vc-official").glob("*.*"),
                      *(args.parent / u / "defended.wav" for u in refs)])
        for path in files:
            prior_digest = archived["assets"].get(str(path))
            if prior_digest and file_sha256(path) != prior_digest:
                raise ValueError(f"Frozen decoder input changed: {path}")
    if margin or output_margin:
        def normalized_text(u):
            return " ".join(source(u).with_suffix(".txt").read_text(encoding="utf-8").casefold().split())

        if set(map(normalized_text, train_contents)) & set(map(normalized_text, contents)):
            raise ValueError("Training and scoring contain the same text")
        speakers = sorted(read(PARENT)["target_map"])
    if margin:
        enrolled = []
        for speaker in speakers:
            clips = sorted(source(speaker + "_000").parent.glob("*.wav"))
            enrolled.append([clips[i] for i in ENROLLMENT_INDICES])
        excluded = {source(u) for u in (*refs, *train_contents, *contents)}
        if excluded & {p for fileset in enrolled for p in fileset}:
            raise ValueError("Enrollment audio overlaps study references or contents")
        files.extend([Path("vguard/decoded_margin_recovery.py"), *(p for batch in enrolled for p in batch),
                      *(source(u).with_suffix(".txt") for u in train_contents),
                      Path("vguard/staged_recovery.py"), Path("vguard/masking.py"),
                      Path("vguard/recovery.py"), Path("vguard/vc/adainvc.py")])
    if output_margin:
        files.extend([Path("vguard/output_margin_recovery.py"), Path("vguard/joint_recovery.py"),
                      Path("vguard/staged_recovery.py"), Path("vguard/masking.py"),
                      Path("vguard/recovery.py"), Path("vguard/vc/adainvc.py"),
                      *(source(u).with_suffix(".txt") for u in train_contents),
                      *sorted(Path("checkpoints/ecapa-local").glob("*.ckpt"))])
    if args.blend_from_retention:
        retention = args.blend_from_retention / "results.json"
        if file_sha256(retention) != read(args.blend_from_retention / "selection.json")["results_sha256"]:
            raise ValueError("Retention results changed")
        fitted = {key(row): row for row in read(retention)["rows"][RETAINED]}
        if fitted.keys() != expected:
            raise ValueError("Incomplete retention data")
        files.append(retention)
    write_json(args.out / "protocol.json", {
        "design": "Known development audio only. Quality selection against trajectory, fixed GE2E/MOSNet/Whisper.",
        "references": refs, "contents": contents, "profiles": [*comparisons, name],
        "assets": {str(path): file_sha256(path) for path in files},
        "selection": "MOS gain >=0.01; no net joint, strict, identity, WER or CER regression; preserve prior passing originals.",
        **({"training_contents": train_contents,
            "steps": output_settings["steps"] if output_margin else 120} if args.decoder_profile else {}),
        **({"warm_start": warm, "selection_baselines": comparisons} if extended else {}),
        **({"spectral_settings": SPECTRAL_SETTINGS} if spectral else {}),
        **({"margin_settings": MARGIN_SETTINGS, "enrollment_indices": ENROLLMENT_INDICES,
            "enrollment_speakers": speakers, "enrollment": [[str(p) for p in paths] for paths in enrolled]} if margin else {}),
        **({"output_margin_settings": output_settings, "output_margin_speakers": speakers} if output_margin else {}),
    })
    cache = args.out / "score-cache.json"
    shutil.copyfile(args.parent / "score-cache.json", cache)
    model, config, attr = load_adainvc("checkpoints/adain-vc-official", "cuda")
    pp = config["preprocess"]
    if args.decoder_profile:
        def mel_for(path):
            mel, _ = get_spectrograms(str(path), **pp)
            return torch.from_numpy(normalize(mel, attr)).T[None].cuda()

        with torch.no_grad():
            training = [model.content_encoder(mel_for(source(u)))[0] for u in train_contents]
            if margin:
                banks = converted_prototypes(model, [[mel_for(path) for path in paths] for paths in enrolled], training)
                print(f"Fitted {len(banks)} banks for {len(speakers)} speakers", flush=True)
    evaluator = StagedEvaluator(cache)
    if output_margin:
        from vguard.joint_recovery import SurrogateSpeaker
        registry_names, registry = evaluator.registries["ecapa"]
        surrogate = SurrogateSpeaker(evaluator.ecapa, pp["sample_rate"]).cuda()
    texts = {u: source(u).with_suffix(".txt").read_text(encoding="utf-8").strip() for u in refs + contents}
    rows = {profile: [] for profile in (*comparisons, name)}
    for u in refs:
        a = controls[u, contents[0]]
        old = starting[u, contents[0]]
        clean_path = archive / "controls" / u / "original.wav"
        protected = args.parent / u / "defended.wav"
        if (file_sha256(clean_path) != a["original"]["sha256"]
                or file_sha256(protected) != old["protected_original_sha256"]):
            raise ValueError(f"Input changed for {u}")
        clean, sr = sf.read(clean_path, dtype="float32")
        noisy, sr2 = sf.read(protected, dtype="float32")
        if sr != pp["sample_rate"] or sr2 != sr:
            raise ValueError("Unexpected sample rate")
        if output_margin:
            wave, meta = output_margin_recovery(
                model, clean, noisy, training, registry, registry_names.index(u.split("_")[0]),
                pp, attr, surrogate, settings=output_settings)
        elif margin:
            wave, meta = margin_cleanup(model, clean, noisy, training, banks, speakers.index(u.split("_")[0]), pp, attr)
        elif spectral:
            wave, meta = spectral_cleanup(model, clean, noisy, training, pp, attr)
        elif args.decoder_profile:
            wave, meta = converted_cleanup(model, clean, noisy, training, pp, attr, args.decoder_profile)
        elif args.blend_from_retention:
            path = args.blend_from_retention / u / "defended.wav"
            if file_sha256(path) != fitted[u, contents[0]]["protected_original_sha256"]:
                raise ValueError(f"Retention waveform changed: {u}")
            cleaned, cleaned_sr = sf.read(path, dtype="float32")
            if cleaned_sr != sr or cleaned.shape != noisy.shape:
                raise ValueError("Unexpected retained waveform layout")
            wave, meta = blend_retaining_embedding(model, clean, noisy, cleaned, pp, attr)
        else:
            wave, meta = clean_perturbation(clean, noisy, pp, "cuda")
            if args.retain_embedding:
                wave, meta = retain_embedding(model, clean, noisy, wave, pp, attr)
        job = args.out / u
        job.mkdir()
        path = job / "defended.wav"
        sf.write(path, wave, sr, subtype="PCM_16")
        if ((margin or output_margin) and meta["fallback"]) or (args.blend_from_retention and meta["fraction"] == 0.):
            if file_sha256(path) != old["protected_original_sha256"]:
                raise ValueError(f"Fallback PCM16 changed: {u}")
            write_json(job / "cleanup.json", {**meta, "exported_snr_db": old["snr_db"]})
            for c in contents:
                rows[TRAJECTORY].append(prior[u, c])
                rows[name].append({**starting[u, c], "profile": name})
                if margin or output_margin:
                    original_conversion = args.parent / u / (c + ".wav")
                    if file_sha256(original_conversion) != starting[u, c]["protected_vc_sha256"]:
                        raise ValueError(f"Fallback conversion changed: {u}, {c}")
                    shutil.copyfile(original_conversion, job / (c + ".wav"))
                    rows[WARM_START].append(starting[u, c])
            summaries = {label: outcome(records) for label, records in rows.items()}
            write_json(args.out / "results.json", {"rows": rows, "summary": summaries})
            print(f"{u}: {len(rows[name])}/{len(expected)} pairs; baseline fallback", flush=True)
            continue
        wave, _ = sf.read(path, dtype="float32")
        score = evaluator.score(path, texts[u])
        snr = float(10 * np.log10(np.mean(clean**2) / max(np.mean((wave-clean)**2), 1e-20)))
        write_json(job / "cleanup.json", {**meta, "exported_snr_db": snr})
        common = {
            "utterance": u, "profile": name, "protected_original_sha256": score["sha256"],
            "original_identity_retained": score["asv_ge2e"] == u.split("_")[0],
            "original_mos": score["mos_original"], "original_wer": score["wer_small_en"],
            "original_cer": score["cer_small_en"], "cohort": old["cohort"], "snr_db": snr,
            "mcd_diagnostic": mcd(clean, wave, sr, use_dtw=False),
        }
        for c in contents:
            archived_row = controls[u, c]
            if (archived_row["clean_vc"]["sha256"] != prior[u, c]["clean_vc_sha256"]
                    or starting[u, c]["clean_vc_sha256"] != prior[u, c]["clean_vc_sha256"]
                    or starting[u, c]["protected_original_sha256"] != old["protected_original_sha256"]):
                raise ValueError("Paired clean conversion changed")
            out = job / (c + ".wav")
            convert(model, config, attr, str(source(c)), str(path), str(out), "cuda")
            converted = evaluator.score(out, texts[c])
            rows[TRAJECTORY].append(prior[u, c])
            if extended:
                rows[WARM_START].append(starting[u, c])
            rows[name].append({
                **common, "content": c, "clean_vc_sha256": prior[u, c]["clean_vc_sha256"],
                "protected_vc_sha256": converted["sha256"],
                "gate": gates(u, a["original"], archived_row["clean_vc"], score, converted),
            })
        summaries = {label: outcome(records) for label, records in rows.items()}
        write_json(args.out / "results.json", {"rows": rows, "summary": summaries})
        print(f"{u}: {len(rows[name])}/{len(expected)} pairs; "
              f"joint {summaries[TRAJECTORY]['full_num']} vs {summaries[name]['full_num']}", flush=True)
    comparisons_checked = {label: selection(rows, name, label) for label in comparisons}
    checks = comparisons_checked if extended else {name: comparisons_checked[TRAJECTORY]}
    write_json(args.out / "selection.json", {"selected": name if all(all(c.values()) for c in checks.values()) else None,
              "checks": checks, "results_sha256": file_sha256(args.out / "results.json"),
              "mean_snr_db": {name: mean(r["snr_db"] for r in records) for name, records in rows.items()}})


if __name__ == "__main__":
    main()
