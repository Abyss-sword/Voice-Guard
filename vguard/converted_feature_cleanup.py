"""Constrain speech cleanup against AdaIN decoder outputs, before vocoding."""
import librosa
import numpy as np
import torch
from torch.nn.functional import mse_loss

from .masking import MaskingProjection, generate_th
from .recovery import constrain_delta
from .staged_recovery import NativeFeatures


PROFILES = {"decoder_match": (1., 1.), "decoder_extend": (1.2, 1.)}


def converted_cleanup(model, original, previous, content, pp, attr, profile):
    """Optimize one PCM16 reference with a fixed decoder target per content."""
    extension, snr_gain = PROFILES[profile]
    if original.ndim != 1 or previous.shape != original.shape or len(content) < 2:
        raise ValueError("Expected paired mono waveforms and multiple content paths")
    device = next(model.parameters()).device
    x, prior = [torch.as_tensor(w, dtype=torch.float32, device=device) for w in (original, previous)]

    def bounds(samples):
        return tuple(map(int, librosa.effects.trim(samples, top_db=pp["top_db"])[1]))

    a, b = bounds(original)
    clean = x[a:b]
    params = {key: pp[key] for key in ("n_fft", "hop_length", "win_length")}
    theta, psd = generate_th(original[a:b], pp["sample_rate"], **params)
    project = MaskingProjection(theta, psd, **params, margin_db=0.).to(device)
    features = NativeFeatures(pp, attr).to(device)

    def embed(full, interval):
        start, end = interval
        return model.speaker_encoder(features(full[start:end]))

    def render(delta):
        return torch.cat((x[:a], clean + delta, x[b:]))

    window = torch.hann_window(512, device=device)

    def magnitude(w):
        return torch.stft(w, 512, 128, window=window, return_complex=True).abs()

    with torch.no_grad():
        parent_delta = prior[a:b] - clean
        power = parent_delta.square().mean().clamp_min(1e-16)
        budget = float(10 * torch.log10(clean.square().mean() / power)) + snr_gain
        origin = embed(x, (a, b))
        parent = embed(prior, bounds(previous))
        target = []
        for c in content:
            old, reference = model.decoder(c, parent), model.decoder(c, origin)
            old_id, ref_id = model.speaker_encoder(old), model.speaker_encoder(reference)
            target.append((old, old_id + (extension - 1.) * (old_id - ref_id),
                           mse_loss(old, reference).clamp_min(1e-7),
                           mse_loss(old_id, ref_id).clamp_min(1e-7)))
        level = magnitude(clean).mean().clamp_min(1e-5) * .1
        clean_log = torch.log1p(magnitude(clean) / level)

    def errors(embedding, i):
        old, target_id, mel_scale, identity_scale = target[i]
        now = model.decoder(content[i], embedding)
        distance = mse_loss(now, old) / mel_scale
        identity = mse_loss(model.speaker_encoder(now), target_id) / identity_scale
        return distance + 2 * identity

    def penalty(delta):
        difference = torch.log1p(magnitude(clean + delta) / level) - clean_log
        return .12 * difference.square().mean() + .01 * delta.square().mean() / power

    delta = constrain_delta(.9 * parent_delta, clean, project, budget, .1).detach().requires_grad_(True)
    optimizer = torch.optim.Adam([delta], lr=.00022)
    best, best_value, trace = None, float("inf"), []
    for step in range(1, 121):
        if (step-1) % 24 == 0:
            interval = bounds(render(delta).detach().cpu().numpy())
        identity = embed(render(delta), interval)
        loss = errors(identity, (step-1) % len(content)) + penalty(delta)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(delta.grad).all():
            raise ValueError("Nonfinite decoder cleanup gradient")
        optimizer.step()
        with torch.no_grad():
            delta.copy_(constrain_delta(delta, clean, project, budget, .1))
            if step % 24 == 0:
                trial = delta.clone()
                for _ in range(15):
                    trial = constrain_delta(trial, clean, project, budget, .1)
                rounded = torch.floor(render(trial) * 32768).clamp(-32768, 32767) / 32768
                wave = rounded.cpu().numpy()
                embedding = embed(rounded, bounds(wave))
                distances = torch.stack([errors(embedding, i) for i in range(len(content))])
                quality = penalty(rounded[a:b]-clean)
                value = float((distances.mean()+distances.max()) / 2 + quality)
                if not np.isfinite(value):
                    raise ValueError("Nonfinite exported objective")
                trace.append({"step": step, "objective": value, "paths": distances.tolist(),
                              "quality_penalty": float(quality)})
                if value < best_value:
                    best, best_value = wave.copy(), value
    return best, {"snr_budget_db": budget, "trace": trace, "crop": [a, b]}
