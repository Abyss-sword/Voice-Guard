"""Reduce local spectral error while preserving an archived decoder trajectory."""
import librosa
import numpy as np
import torch
from torch.nn.functional import avg_pool2d, mse_loss

from .masking import MaskingProjection, generate_th
from .recovery import constrain_delta
from .staged_recovery import NativeFeatures


PROFILE = "decoder_spectral"
WARM_START = "decoder_extend"
SETTINGS = {
    "fft_sizes": (256, 1024),
    "floor_fraction": .001,
    "snr_gain_db": 1.5,
    "spectral_weight": .25,
    "learning_rate": .00015,
    "steps": 120,
    "checkpoint_every": 24,
    "export_projection_steps": 15,
}


def spectrum(wave, window):
    return torch.stft(wave, len(window), len(window)//4, window=window, return_complex=True)


def spectral_terms(clean, parent_delta, settings):
    terms = []
    for size in settings["fft_sizes"]:
        window = torch.hann_window(size, device=clean.device)
        power = spectrum(clean, window).abs().square()
        local = avg_pool2d(power[None, None], (5, 5), stride=1, padding=2,
                           count_include_pad=False)[0, 0]
        denominator = local + (power.mean() * settings["floor_fraction"]).clamp_min(1e-10)
        scale = (spectrum(parent_delta, window).abs().square() / denominator).mean()
        terms.append((window, denominator, scale.clamp_min(1e-8)))
    return terms


def spectral_error(delta, terms):
    return torch.stack([(spectrum(delta, window).abs().square() / floor).mean() / scale
                        for window, floor, scale in terms]).mean()


def spectral_cleanup(model, original, previous, content, pp, attr):
    """Optimize one archived PCM16 reference without using the scoring models."""
    if original.ndim != 1 or previous.shape != original.shape or len(content) < 2:
        raise ValueError("Expected paired mono waveforms and multiple content paths")
    settings = SETTINGS
    device = next(model.parameters()).device
    x, prior = [torch.as_tensor(w, dtype=torch.float32, device=device) for w in (original, previous)]

    def bounds(samples):
        return tuple(map(int, librosa.effects.trim(samples, top_db=pp["top_db"])[1]))

    a, b = bounds(original)
    clean = x[a:b]
    parent_delta = prior[a:b] - clean
    params = {key: pp[key] for key in ("n_fft", "hop_length", "win_length")}
    theta, psd = generate_th(original[a:b], pp["sample_rate"], **params)
    project = MaskingProjection(theta, psd, **params, margin_db=0.).to(device)
    features = NativeFeatures(pp, attr).to(device)

    def embed(full, interval):
        start, end = interval
        return model.speaker_encoder(features(full[start:end]))

    def render(delta):
        return torch.cat((x[:a], clean + delta, x[b:]))

    with torch.no_grad():
        power = parent_delta.square().mean().clamp_min(1e-16)
        budget = float(10 * torch.log10(clean.square().mean() / power)) + settings["snr_gain_db"]
        terms = spectral_terms(clean, parent_delta, settings)
        start = embed(prior, bounds(previous))
        origin = embed(x, (a, b))
        targets = []
        for c in content:
            parent, reference = model.decoder(c, start), model.decoder(c, origin)
            parent_id = model.speaker_encoder(parent)
            targets.append((parent, parent_id, mse_loss(parent, reference).clamp_min(1e-7),
                            mse_loss(parent_id, model.speaker_encoder(reference)).clamp_min(1e-7)))

    def decoder_error(embedding, i):
        mel, identity, mel_scale, identity_scale = targets[i]
        decoded = model.decoder(content[i], embedding)
        return (mse_loss(decoded, mel) / mel_scale
                + 2 * mse_loss(model.speaker_encoder(decoded), identity) / identity_scale)

    def constrain(delta):
        return constrain_delta(delta, clean, project, budget, .1)

    delta = constrain(parent_delta).detach().requires_grad_(True)
    optimizer = torch.optim.Adam([delta], lr=settings["learning_rate"])
    best, best_value, trace = None, float("inf"), []
    every = settings["checkpoint_every"]
    for step in range(1, settings["steps"] + 1):
        if (step-1) % every == 0:
            interval = bounds(render(delta.detach()).cpu().numpy())
        embedding = embed(render(delta), interval)
        loss = decoder_error(embedding, (step-1) % len(content)) + settings["spectral_weight"] * spectral_error(delta, terms)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(delta.grad).all():
            raise ValueError("Nonfinite spectral cleanup gradient")
        optimizer.step()
        with torch.no_grad():
            delta.copy_(constrain(delta))
            if step % every == 0:
                trial = delta
                for _ in range(settings["export_projection_steps"]):
                    trial = constrain(trial)
                rounded = torch.floor(render(trial) * 32768).clamp(-32768, 32767) / 32768
                wave = rounded.cpu().numpy()
                embedding = embed(rounded, bounds(wave))
                distances = torch.stack([decoder_error(embedding, i) for i in range(len(content))])
                quality = float(spectral_error(rounded[a:b]-clean, terms))
                value = float((distances.mean()+distances.max()) / 2) + settings["spectral_weight"] * quality
                if not np.isfinite(value):
                    raise ValueError("Nonfinite exported spectral objective")
                trace.append({"step": step, "objective": value, "paths": distances.tolist(),
                              "relative_spectral_error": quality})
                if value < best_value:
                    best, best_value = wave.copy(), value
    return best, {"snr_budget_db": budget, "trace": trace, "crop": [a, b]}
