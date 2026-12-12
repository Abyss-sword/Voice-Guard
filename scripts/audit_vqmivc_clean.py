"""Compare clean VQMIVC reference paths and content sources on development pairs."""

import argparse
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vguard.asv import embed_wav, load_ecapa
from vguard.metrics.mos_original import OriginalMOSNet
from vguard.run_state import file_sha256, utterance_seed, write_json
from vguard.vc.vqmivc import VQMIVC


REFERENCES = ("p225_104", "p226_073", "p227_072", "p228_072", "p229_072", "p230_076")
CONTENTS = ("p226_002", "p226_004", "p231_003", "p232_004")
SEED = 2026110908


def input_wav(utterance, directory=Path("data/VCTK22")):
    return directory / utterance.split("_")[0] / (utterance + ".wav")


def trimmed_audio(source, directory):
    import librosa

    wave, rate = sf.read(source, dtype="float64")
    _, interval = librosa.effects.trim(wave, top_db=30)
    start, end = map(int, interval)
    padding = round(.12 * rate)
    start, end = max(0, start - padding), min(len(wave), end + padding)
    path = directory / source.name
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave[start:end], rate, subtype="DOUBLE")
    return path, {"start": start, "end": end, "input_samples": len(wave), "rate": rate,
                  "sha256": file_sha256(path)}


def summarize(rows, paths, contents):
    groups = {}
    for path in paths:
        for content in contents:
            subset = [row for row in rows if row["path"] == path and row["content"] == content]
            if not subset:
                continue
            groups.setdefault(path, {})[content] = {
                "pairs": len(subset),
                "mos_mean": mean(row["mos"] for row in subset),
                "identity_ok": sum(row["identity_ok"] for row in subset),
                "identity_and_mos_ok": sum(row["identity_and_mos_ok"] for row in subset),
            }
            if "ge2e_identity_ok" in subset[0]:
                groups[path][content].update(
                    ge2e_identity_ok=sum(row["ge2e_identity_ok"] for row in subset),
                    wer_mean=mean(row["wer_small_en"] for row in subset),
                    clean_full_quality_ok=sum(row["clean_full_quality_ok"] for row in subset),
                )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--controls-dir", type=Path)
    parser.add_argument("--native-reference-dir", type=Path, default=Path("data/VCTK22"))
    parser.add_argument("--model-dir", type=Path, default=Path("checkpoints/vqmivc-official"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="One reference and one content only")
    parser.add_argument("--full-eval", action="store_true", help="Also run GE2E and Whisper")
    parser.add_argument("--trim-source", action="store_true", help="Test a fixed 30 dB edge trim")
    parser.add_argument("--compare-reference-trim", action="store_true",
                        help="Add paired conversions with 30 dB reference edge trim and 120 ms padding")
    parser.add_argument("--cohort", type=Path, help="Fixed JSON with references, contents and paths")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cohort = (json.loads(args.cohort.read_text(encoding="utf-8")) if args.cohort else
              {"references": REFERENCES, "contents": CONTENTS, "paths": ("native", "adain_pcm")})
    refs, contents, paths = (cohort[key] for key in ("references", "contents", "paths"))
    if (not refs or not contents or not paths or not set(paths) <= {"native", "adain_pcm"}
            or any(len(items) != len(set(items)) for items in (refs, contents, paths))):
        parser.error("cohort must contain references, contents and valid paths")
    if args.compare_reference_trim and args.trim_source:
        parser.error("compare reference trim with unmodified content sources")
    if "adain_pcm" in paths and args.controls_dir is None:
        parser.error("--controls-dir is required for adain_pcm")
    if args.smoke:
        refs, contents = refs[:1], contents[:1]
    jobs = [
        (utterance, content, kind, input_wav(content), reference)
        for utterance in refs
        for content in contents
        for kind in paths
        for reference in [input_wav(utterance, args.native_reference_dir) if kind == "native"
                          else args.controls_dir / utterance / "original.wav"]
    ]
    if args.compare_reference_trim:
        jobs = [(u, c, variant, source, reference) for u, c, kind, source, reference in jobs
                for variant in (kind, kind + "_trim")]
        paths = [path for kind in paths for path in (kind, kind + "_trim")]
    assets = {
        path for _, _, _, source, reference in jobs for path in (source, reference)
    } | {
        args.model_dir / "VQMIVC-model.ckpt-500.pt",
        args.model_dir / "vocoder/checkpoint-3000000steps.pkl",
        args.model_dir / "vocoder/config.yml",
        Path("outputs/registry.npz"),
        Path("third_party/vqmivc/mel_stats/stats.npy"),
        Path("checkpoints/mosnet-original/cnn_blstm.h5"),
    }
    if args.full_eval:
        assets.update(input_wav(content).with_suffix(".txt") for content in contents)
        assets.add(Path("outputs/paper_quality/ge2e-registry.npz"))
        assets.update(ROOT / "vguard/metrics" / name for name in ("staged.py", "wer.py", "mos_original.py"))
    protocol = {
        "split": cohort.get("design", "previously observed development references, clean input only"),
        "refs": list(refs),
        "contents": list(contents),
        "paths": list(paths),
        "seed": SEED,
        "planned_rows": len(jobs),
        "scores": ("GE2E/MOSNet/Whisper small.en, with ECAPA for comparison; no defense rate"
                   if args.full_eval else "MOSNet and ECAPA only; no WER or defense rate"),
        "device": args.device,
        "torch": torch.__version__,
        "script_sha256": file_sha256(__file__),
        "adapter_sha256": file_sha256(ROOT / "vguard/vc/vqmivc.py"),
        "source_preprocessing": "30 dB edge trim, 120 ms padding" if args.trim_source else "none",
        "reference_preprocessing": {kind: ("30 dB edge trim, 120 ms padding" if kind.endswith("_trim") else "none")
                                    for kind in paths},
        "cohort_sha256": file_sha256(args.cohort) if args.cohort else None,
        "assets": {path.as_posix(): file_sha256(path) for path in sorted(assets)},
    }
    args.out.mkdir(parents=True, exist_ok=False)
    if args.trim_source:
        prepared = {content: trimmed_audio(input_wav(content), args.out / "sources") for content in contents}
        protocol["source_crops"] = {content: meta for content, (_, meta) in prepared.items()}
    if args.compare_reference_trim:
        trimmed_refs = {}
        protocol["reference_crops"] = {}
        for utterance, _, kind, _, reference in jobs:
            if kind.endswith("_trim") and (kind, utterance) not in trimmed_refs:
                path, meta = trimmed_audio(reference, args.out / "references" / kind / utterance)
                trimmed_refs[kind, utterance] = path
                protocol["reference_crops"].setdefault(kind, {})[utterance] = meta
    write_json(args.out / "protocol.json", protocol)
    model = VQMIVC(args.model_dir, args.device)
    if args.full_eval:
        from vguard.metrics.staged import StagedEvaluator
        evaluator = StagedEvaluator(args.out / "score-cache.json", device=args.device, asr_models=("small.en",))
    else:
        mosnet = OriginalMOSNet(device=args.device)
        asv = load_ecapa(device=args.device)
        with np.load("outputs/registry.npz", allow_pickle=True) as archive:
            names, registry = list(archive["names"]), archive["embeddings"]
        registry = registry / np.linalg.norm(registry, axis=1, keepdims=True)
    rows = []
    for utterance, content, kind, source, reference in jobs:
        seed = utterance_seed(SEED, utterance + ":" + content)
        output = args.out / kind / utterance / (content + ".wav")
        convert_source = prepared[content][0] if args.trim_source else source
        convert_reference = trimmed_refs[kind, utterance] if kind.endswith("_trim") else reference
        conversion = model.convert(convert_source, convert_reference, output, seed=seed)
        speaker = utterance.split("_")[0]
        if args.full_eval:
            reference_text = source.with_suffix(".txt").read_text(encoding="utf-8").strip()
            score = evaluator.score(output, reference_text)
            predicted, mos = score["asv_ecapa"], score["mos_original"]
        else:
            wave, sr = sf.read(output, dtype="float32")
            embedding = embed_wav(asv, wave, sr)
            predicted = str(names[int((registry @ embedding).argmax())])
            mos = mosnet.score(wave, sr)
        identity_ok = predicted == speaker
        row = {
            "utterance": utterance, "content": content, "path": kind,
            "mos": mos, "predicted": predicted, "identity_ok": identity_ok,
            "identity_and_mos_ok": identity_ok and mos >= 3,
            "sha256": file_sha256(output), "conversion": conversion,
        }
        if args.full_eval:
            ge2e_ok = score["asv_ge2e"] == speaker
            similarities = score["similarities_ge2e"]
            ge2e_margin = similarities[speaker] - max(v for name, v in similarities.items() if name != speaker)
            row.update(ge2e_predicted=score["asv_ge2e"], ge2e_identity_ok=ge2e_ok,
                       ge2e_margin=ge2e_margin, transcript=reference_text,
                       hypothesis_small_en=score["hypothesis_small_en"],
                       wer_small_en=score["wer_small_en"],
                       clean_full_quality_ok=ge2e_ok and mos >= 3 and score["wer_small_en"] <= .10)
        rows.append(row)
        write_json(args.out / "results.json", {
            "completed_rows": len(rows), "planned_rows": len(jobs),
            "by_path_and_content": summarize(rows, paths, contents), "rows": rows,
        })
        print(f"{len(rows)}/{len(jobs)} {utterance} {content} {kind} MOS {mos:.3f} ASV {predicted}",
              flush=True)


if __name__ == "__main__":
    main()
