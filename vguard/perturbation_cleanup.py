"""Reduce exposed noise in an existing protected reference."""
import librosa
import numpy as np
import torch
from torch.nn.functional import avg_pool2d

from .masking import MaskingProjection, generate_th
from .recovery import constrain_delta


@torch.inference_mode()
def clean_perturbation(original, protected, pp, device):
    if original.ndim != 1 or protected.shape != original.shape:
        raise ValueError("Cleanup requires aligned mono waveforms")
    sr = pp["sample_rate"]
    _, (a, b) = librosa.effects.trim(original, top_db=pp["top_db"])
    reference = original[a:b]
    original_delta = protected[a:b] - reference
    p = {k: pp[k] for k in ("n_fft", "hop_length", "win_length")}
    theta, psd = generate_th(reference, sr, **p)
    project = MaskingProjection(theta, psd, **p, margin_db=0.).to(device)
    x, delta = [torch.as_tensor(data, device=device) for data in (reference, original_delta)]
    window = torch.hann_window(p["win_length"], device=device)
    params = dict(p, window=window, center=True)

    def spectrum(wave):
        return torch.stft(wave, **params, pad_mode="reflect", return_complex=True)

    def local_power(stft):
        return avg_pool2d(stft.abs().square()[None, None], (5, 5), stride=1, padding=2)[0, 0]

    noise = spectrum(delta)
    signal_power, noise_power = local_power(spectrum(x)), local_power(noise)
    gain = .5 + .5 * signal_power / (signal_power + 12 * noise_power).clamp_min(1e-12)
    delta = torch.istft(noise * gain, **params, length=x.numel())
    budget = float(10 * torch.log10(x.square().mean() / max(float(np.mean(original_delta**2)), 1e-20)))
    for _ in range(30):
        delta = constrain_delta(delta, x, project, budget, .1)
    wave = original.copy()
    wave[a:b] += delta.cpu().numpy()
    return wave, {"budget_db": budget, "crop": [int(a), int(b)], "mean_gain": float(gain.mean())}
