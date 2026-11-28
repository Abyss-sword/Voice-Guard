"""Fit the native AdaIN reference displacement under a smaller noise budget."""
import librosa
import numpy as np
import torch

from .joint_recovery import spectral_consistency
from .masking import MaskingProjection, generate_th
from .recovery import constrain_delta
from .staged_recovery import NativeFeatures


def restore_trajectory(model, original, parent, pp, attr):
    device = next(model.parameters()).device
    sr = pp["sample_rate"]

    def bounds(samples):
        return tuple(map(int, librosa.effects.trim(samples, top_db=pp["top_db"])[1]))

    a, b = bounds(original)
    crop = original[a:b]
    p = {k: pp[k] for k in ("n_fft", "hop_length", "win_length")}
    theta, psd = generate_th(crop, sr, **p)
    project = MaskingProjection(theta, psd, **p, margin_db=0.).to(device)
    features = NativeFeatures(pp, attr).to(device)
    x, y = [torch.as_tensor(v, device=device) for v in (original, parent)]
    base, ref = x[a:b], y[a:b]

    def embed(wave, interval):
        i, j = interval
        return model.speaker_encoder(features(wave[i:j]))

    def full(delta):
        return torch.cat((x[:a], base + delta, x[b:]))

    with torch.no_grad():
        ec = embed(x, (a, b))
        displacement = embed(y, bounds(parent)) - ec
        target = ec + 1.6 * displacement
        scale = displacement.square().mean().clamp_min(1e-12)
        spec_scale = spectral_consistency(base, ref).clamp_min(.001)
        power = (base - ref).square().mean().clamp_min(1e-14)
        budget = max(22., float(10 * torch.log10(base.square().mean() / power)) + 2.)

    def loss(delta, interval):
        err = (embed(full(delta), interval) - target).square().mean() / scale
        spectral = spectral_consistency(base, base + delta) / spec_scale
        return err + .10 * spectral + .05 * delta.square().mean() / power

    delta = (.72 * (ref - base)).detach().requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=.00035)
    interval = (a, b)
    best, best_score, trace = None, float("inf"), []
    for step in range(1, 289):
        if (step - 1) % 24 == 0:
            interval = bounds(full(delta).detach().cpu().numpy())
        opt.zero_grad(set_to_none=True)
        value = loss(delta, interval)
        value.backward()
        if not torch.isfinite(delta.grad).all():
            raise ValueError("Nonfinite trajectory gradient")
        opt.step()
        with torch.no_grad():
            delta.copy_(constrain_delta(delta, base, project, budget, .1))
            if step % 24 == 0:
                export = delta.clone()
                for _ in range(20):
                    export = constrain_delta(export, base, project, budget, .1)
                rounded = torch.floor(full(export) * 32768).clamp(-32768, 32767) / 32768
                samples = rounded.cpu().numpy()
                realized = rounded[a:b] - base
                score = float(loss(realized, bounds(samples)))
                trace.append({"step": step, "objective": score})
                if score < best_score:
                    best_score, best = score, samples.copy()
    return best, {"budget_db": budget, "trace": trace, "parent_crop": bounds(parent),
                  "original_crop": [a, b], "result_crop": bounds(best),
                  "native_scale": float(scale)}
