"""Measure the clean AdaIN control coverage of a frozen target/content cohort."""

import argparse
import json
from pathlib import Path
import sys

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vguard.audio import load_audio
from vguard.metrics.staged import StagedEvaluator
from vguard.run_state import file_sha256, write_json
from vguard.vc.adainvc import convert, load_adainvc


def corpus(utterance):
    return Path("data/VCTK22") / utterance.split("_")[0] / (utterance + ".wav")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    refs, contents = cohort["references"], cohort["contents"]
    if not refs or not contents or len(set(refs + contents)) != len(refs) + len(contents):
        raise ValueError("Cohort must contain distinct targets and contents")
    checkpoint = Path("checkpoints/adain-vc-official")
    assets = [path for u in refs + contents for path in (corpus(u), corpus(u).with_suffix(".txt"))]
    assets += [path for path in sorted(checkpoint.iterdir()) if path.is_file()]
    assets += [Path(name) for name in ("outputs/registry.npz", "outputs/paper_quality/ge2e-registry.npz",
                                     "checkpoints/mosnet-original/cnn_blstm.h5")]
    protocol = {
        "design": cohort["design"], "cohort_sha256": file_sha256(args.cohort),
        "script_sha256": file_sha256(__file__), "references": refs, "contents": contents,
        "planned_rows": len(refs) * len(contents),
        "gates": "GE2E identity, Original MOSNet >= 3, Whisper small.en WER <= 0.10",
        "assets": {str(path): file_sha256(path) for path in assets},
    }
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "protocol.json", protocol)
    model, config, attr = load_adainvc(str(checkpoint), "cuda")
    sr = config["preprocess"]["sample_rate"]
    evaluator = StagedEvaluator(args.out / "score-cache.json")
    texts = {u: corpus(u).with_suffix(".txt").read_text(encoding="utf-8").strip() for u in refs + contents}
    rows, originals = [], {}
    for u in refs:
        work = args.out / "controls" / u
        work.mkdir(parents=True)
        target = work / "original.wav"
        sf.write(target, load_audio(corpus(u), sr), sr, subtype="PCM_16")
        originals[u] = evaluator.score(target, texts[u])
        owner = u.split("_")[0]
        for c in contents:
            converted = work / (c + ".wav")
            convert(model, config, attr, str(corpus(c)), str(target), str(converted), "cuda")
            score = evaluator.score(converted, texts[c])
            identity_ok = score["asv_ge2e"] == owner
            mos_ok = score["mos_original"] >= 3
            wer_ok = score["wer_small_en"] <= .10
            rows.append({
                "utterance": u, "content": c, "score": score, "identity_ok": identity_ok,
                "mos_ok": mos_ok, "wer_ok": wer_ok,
                "clean_full_quality_ok": identity_ok and mos_ok and wer_ok,
            })
        write_json(args.out / "results.json", {"rows": rows, "originals": originals})
        print(f"{u}: {len(rows)}/{protocol['planned_rows']} controls; "
              f"{sum(r['clean_full_quality_ok'] for r in rows)} pass all gates", flush=True)


if __name__ == "__main__":
    main()
