"""Compare the reconstruction proxies to the official PCM16 conversion."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vguard.asv import load_ecapa
from vguard.joint_recovery import SurrogateSpeaker, WaveformReconstructor, identity_margin
from vguard.run_state import file_sha256, write_json
from vguard.staged_recovery import NativeFeatures
from vguard.vc.adainvc import convert, get_spectrograms, load_adainvc, normalize
from tools.audit_trajectory_study import read


@torch.no_grad()
def run(study, parent):
    protocol = read(study / "protocol.json")
    config_settings = protocol["output_margin_settings"]
    device = "cuda"
    torch.set_num_threads(1)
    model, config, attr = load_adainvc("checkpoints/adain-vc-official", device)
    pp = config["preprocess"]
    features = NativeFeatures(pp, attr).to(device)
    classifier = SurrogateSpeaker(load_ecapa(device), pp["sample_rate"]).to(device)
    registry_path = "outputs/registry.npz"
    with np.load(registry_path) as package:
        names = list(package["names"])
        registry = torch.from_numpy(package["embeddings"]).to(device)
    train = config_settings["training_gl_iterations"]
    proxies = {n: WaveformReconstructor({**pp, "n_iter": n}, attr).to(device) for n in (train, pp["n_iter"])}
    contents = {}
    for c in protocol["training_contents"]:
        path = Path("data/VCTK22") / c.split("_")[0] / (c + ".wav")
        mel, _ = get_spectrograms(str(path), **pp)
        contents[c] = path, model.content_encoder(torch.from_numpy(normalize(mel, attr)).T[None].to(device))[0]

    rows = []
    with TemporaryDirectory() as directory:
        path = Path(directory) / "official.wav"
        refs = protocol["references"][:3]
        for u in refs:
            warm = parent / u / "defended.wav"
            if file_sha256(warm) != protocol["assets"][str(warm)]:
                raise ValueError(f"Warm-start waveform changed: {u}")
            wave, sr = sf.read(warm, dtype="float32")
            if sr != pp["sample_rate"]:
                raise ValueError("Warm-start sample rate differs")
            crop, _ = librosa.effects.trim(wave, top_db=pp["top_db"])
            embedding = model.speaker_encoder(features(torch.from_numpy(crop).to(device)))
            index = names.index(u.split("_")[0])

            def margin(samples):
                return float(identity_margin(classifier(samples), registry, index).mean())

            for c, (source, content) in contents.items():
                convert(model, config, attr, str(source), str(warm), str(path), device)
                official, _ = sf.read(path, dtype="float32")
                official_margin = margin(torch.from_numpy(official).to(device))
                mel = model.decoder(content, embedding)
                result = {}
                for iterations, reconstruct in proxies.items():
                    samples = reconstruct(mel)
                    _, interval = librosa.effects.trim(samples.cpu().numpy())
                    samples = torch.floor(samples[slice(*map(int, interval))] * 32768).clamp(-32768, 32767) / 32768
                    value = margin(samples)
                    result[str(iterations)] = {"margin": value, "difference": value - official_margin}
                rows.append({"utterance": u, "content": c, "official_margin": official_margin,
                             "official_sha256": file_sha256(path), "proxies": result})
    return {"protocol_sha256": file_sha256(study / "protocol.json"), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    write_json(args.study / "forward-parity.json", run(args.study, args.parent))
