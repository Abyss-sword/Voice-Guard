"""Compare enrollment resampling paths without changing any evaluator registry."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch
from resemblyzer import VoiceEncoder, preprocess_wav

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vguard.audio import load_audio
from vguard.run_state import file_sha256, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unit(vector):
    return vector / np.linalg.norm(vector)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    receipt = Path("docs/evidence/2026-11-09-quality/ge2e-resources.json")
    registry = Path("outputs/paper_quality/ge2e-registry.npz")
    assets = read(receipt)
    if file_sha256(registry) != assets["registry_sha256"]:
        raise ValueError("Historical GE2E registry digest mismatch")
    with np.load(registry, allow_pickle=False) as bank:
        names, old = bank["names"].tolist(), bank["embeddings"]
    encoder = VoiceEncoder(device="cuda", verbose=False)
    direct, rebuilt = [], []
    enrollments = assets["enrollment_sha256"]
    for speaker in names:
        rows = [[], []]
        files = sorted(Path(f) for f in enrollments if Path(f).parent.name == speaker)
        if len(files) != 30:
            raise ValueError("Enrollment receipt must contain 30 clips per speaker")
        for path in files:
            if file_sha256(path) != enrollments[path.as_posix()]:
                raise ValueError(f"Enrollment digest mismatch: {path}")
            wave, sr = sf.read(path, dtype="float32", always_2d=True)
            rows[0].append(encoder.embed_utterance(preprocess_wav(wave.mean(1), source_sr=sr)))
            rows[1].append(encoder.embed_utterance(preprocess_wav(load_audio(path, 24000), source_sr=24000)))
        direct.append(unit(np.mean(rows[0], axis=0)))
        rebuilt.append(unit(np.mean(rows[1], axis=0)))
        print(f"{speaker}: enrolled", flush=True)
    direct, rebuilt = np.asarray(direct), np.asarray(rebuilt)
    audit = Path("outputs/quality_adain_clean/2026-11-18")
    clean = read(audit / "results.json")["originals"]
    rows = []
    for u, known in clean.items():
        path = audit / "controls" / u / "original.wav"
        if file_sha256(path) != known["sha256"]:
            raise ValueError(f"Clean input digest mismatch: {u}")
        wave, sr = sf.read(path, dtype="float32")
        voiced = preprocess_wav(wave, source_sr=sr)
        embedding = encoder.embed_utterance(voiced)
        target = names.index(u.split("_")[0])
        scores = {}
        for label, bank in (("historical", old), ("rebuilt", rebuilt), ("direct16k", direct)):
            dots = bank @ embedding
            other = float(np.max(np.delete(dots, target)))
            scores[label] = {"prediction": names[int(dots.argmax())], "own_margin": float(dots[target])-other}
        rows.append({"utterance": u, "voiced_s": len(voiced)/16000, "scores": scores})
    write_json(args.out, {
        "code_sha256": file_sha256(__file__), "enrollment_receipt_sha256": file_sha256(receipt),
        "registry_sha256": file_sha256(registry), "clean_results_sha256": file_sha256(audit / "results.json"),
        "largest_rebuild_error": float(np.max(np.abs(old-rebuilt))),
        "mean_direct_registry_cosine": float(np.sum(old*direct, axis=1).mean()),
        "correct": {label: sum(r["scores"][label]["prediction"] == r["utterance"].split("_")[0]
                               for r in rows) for label in ("historical", "rebuilt", "direct16k")},
        "rows": rows,
    })


if __name__ == "__main__":
    main()
