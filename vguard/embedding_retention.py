"""Restore a protected reference's native AdaIN representation after cleanup."""
import librosa
import numpy as np
import torch

from .masking import MaskingProjection, generate_th
from .recovery import constrain_delta
from .staged_recovery import NativeFeatures


def retain_embedding(model, original, previous, cleaned, pp, attr):
    device = next(model.parameters()).device
    sr = pp["sample_rate"]

    def bounds(wave):
        return tuple(map(int, librosa.effects.trim(wave, top_db=pp["top_db"])[1]))

    a, b = bounds(original)
    x, parent = [torch.as_tensor(w, device=device) for w in (original, previous)]
    base = x[a:b]
    p = {k: pp[k] for k in ("n_fft", "hop_length", "win_length")}
    theta, psd = generate_th(original[a:b], sr, **p)
    project = MaskingProjection(theta, psd, **p, margin_db=0.).to(device)
    features = NativeFeatures(pp, attr).to(device)

    def embed(wave, interval):
        start, end = interval
        return model.speaker_encoder(features(wave[start:end]))

    def render(delta):
        return torch.cat((x[:a], base + delta, x[b:]))

    window = torch.hann_window(512, device=device)

    def magnitude(wave):
        return torch.stft(wave, 512, 128, window=window, return_complex=True).abs()

    with torch.no_grad():
        anchor = embed(parent, bounds(previous))
        scale = (anchor - embed(x, (a, b))).square().mean().clamp_min(1e-10)
        parent_delta = parent[a:b] - base
        power = parent_delta.square().mean().clamp_min(1e-16)
        budget = float(10 * torch.log10(base.square().mean() / power)) + .5
        clean_magnitude = magnitude(base)
        compression = clean_magnitude.mean().clamp_min(1e-5) * .1
        log_clean = torch.log1p(clean_magnitude / compression)

    def scores(delta, interval):
        drift = (embed(render(delta), interval) - anchor).square().mean() / scale
        spectral = (torch.log1p(magnitude(base + delta) / compression) - log_clean).square().mean()
        return drift, spectral

    delta = (torch.as_tensor(cleaned[a:b], device=device) - base).detach().requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=.0002)
    best, best_score, trace = None, float("inf"), []
    for step in range(1, 145):
        if (step - 1) % 24 == 0:
            interval = bounds(render(delta).detach().cpu().numpy())
        opt.zero_grad(set_to_none=True)
        drift, spectral = scores(delta, interval)
        loss = drift + 1.5 * spectral + .02 * delta.square().mean() / power
        loss.backward()
        if not torch.isfinite(delta.grad).all():
            raise ValueError("Nonfinite embedding retention gradient")
        opt.step()
        with torch.no_grad():
            delta.copy_(constrain_delta(delta, base, project, budget, .1))
            if step % 24 == 0:
                trial = delta.clone()
                for _ in range(15):
                    trial = constrain_delta(trial, base, project, budget, .1)
                rounded = torch.floor(render(trial) * 32768).clamp(-32768, 32767) / 32768
                wave = rounded.cpu().numpy()
                actual = rounded[a:b] - base
                drift, spec = scores(actual, bounds(wave))
                objective = float(drift + 1.5 * spec + .02 * actual.square().mean() / power)
                trace.append({"step": step, "objective": objective, "embedding_drift": float(drift),
                              "log_spectral_error": float(spec)})
                if objective < best_score:
                    best, best_score = wave.copy(), objective
    return best, {"budget_db": budget, "crop": [a, b], "trace": trace}


@torch.inference_mode()
def blend_retaining_embedding(model, original, previous, cleaned, pp, attr):
    """Try the largest PCM16 blend that stays close to the previous embedding."""
    device = next(model.parameters()).device
    features = NativeFeatures(pp, attr).to(device)

    def embed(wave):
        trimmed, _ = librosa.effects.trim(wave, top_db=pp["top_db"])
        tensor = torch.as_tensor(trimmed, device=device)
        return model.speaker_encoder(features(tensor))

    anchor = embed(previous)
    displacement = float((anchor - embed(original)).square().mean().sqrt())
    variance = max(float(np.mean((previous-original)**2)), 1e-20)
    for alpha in (.5, .4375, .375, .3125, .25, .1875, .125, .0625):
        candidate = np.floor((previous + alpha * (cleaned-previous)) * 32768)
        candidate = candidate.clip(-32768, 32767) / 32768
        gain = float(10 * np.log10(variance / max(float(np.mean((candidate-original)**2)), 1e-20)))
        if gain < .45:
            continue
        drift = float((embed(candidate) - anchor).square().mean().sqrt()) / max(displacement, 1e-8)
        if drift <= .05:
            return candidate, {"fraction": alpha, "relative_embedding_rms": drift, "snr_gain_db": gain}
    return previous, {"fraction": 0., "relative_embedding_rms": 0., "snr_gain_db": 0.}
