"""Refine protected references against content-specific converted enrollment."""
import librosa
import numpy as np
import torch
from torch.nn import functional as F

from .decoder_spectral_cleanup import spectral_error, spectral_terms, SETTINGS as SPECTRAL_SETTINGS
from .masking import MaskingProjection, generate_th
from .recovery import constrain_delta
from .staged_recovery import NativeFeatures

PROFILE = "decoded_margin"
CONTENTS = ("p238_013", "p236_016", "p240_019")
ENROLLMENT_INDICES = (0, 7, 14, 21)
SETTINGS = {
    "steps": 120, "check_every": 24, "learning_rate": .00015,
    "min_worst_margin_gain": .015, "max_path_margin_regression": .005,
    "min_snr_gain_db": .25, "spectral_weight": .03,
}


@torch.no_grad()
def converted_prototypes(model, enrolled, contents):
    """One bank per training content: input reference and output text are decoupled."""
    identities = [torch.cat([model.speaker_encoder(mel) for mel in speaker]) for speaker in enrolled]
    banks = []
    for content in contents:
        vectors = []
        for identity in identities:
            output = model.decoder(content.expand(len(identity), -1, -1), identity)
            vectors.append(F.normalize(model.speaker_encoder(output), dim=-1).mean(0))
        banks.append(F.normalize(torch.stack(vectors), dim=-1))
    return banks


def margin_cleanup(model, original, previous, contents, banks, own, pp, attr):
    if original.ndim != 1 or previous.shape != original.shape or len(contents) != len(banks) or not contents:
        raise ValueError("Incompatible references or training paths")
    device = next(model.parameters()).device
    x, start = [torch.as_tensor(w, dtype=torch.float32, device=device) for w in (original, previous)]
    s = SETTINGS

    def bounds(samples):
        return tuple(map(int, librosa.effects.trim(samples, top_db=pp["top_db"])[1]))

    a, b = bounds(original)
    clean = x[a:b]
    initial = start[a:b] - clean
    params = {k: pp[k] for k in ("n_fft", "hop_length", "win_length")}
    theta, power = generate_th(original[a:b], pp["sample_rate"], **params)
    project = MaskingProjection(theta, power, **params, margin_db=0.).to(device)
    native = NativeFeatures(pp, attr).to(device)

    def render(delta):
        return torch.cat((x[:a], clean + delta, x[b:]))

    def embedding(full, crop):
        return model.speaker_encoder(native(full[slice(*crop)]))

    def margin(emb, i):
        decoded = model.decoder(contents[i], emb)
        sim = F.normalize(model.speaker_encoder(decoded), dim=-1) @ banks[i].T
        return (sim[:, own] - torch.cat((sim[:, :own], sim[:, own+1:]), dim=1).max(1).values).mean()

    with torch.no_grad():
        in_power = initial.square().mean().clamp_min(1e-16)
        full_power = (start-x).square().mean().clamp_min(1e-16)
        budget = float(10 * torch.log10(clean.square().mean() / in_power)) + s["min_snr_gain_db"]
        terms = spectral_terms(clean, initial, SPECTRAL_SETTINGS)
        initial_embedding = embedding(start, bounds(previous))
        before = torch.stack([margin(initial_embedding, i) for i in range(len(contents))])

    def constrain(delta):
        return constrain_delta(delta, clean, project, budget, .1)

    delta = constrain(initial).detach().requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=s["learning_rate"])
    best, best_value, chosen, trace = previous, float(before.max()), None, []
    for step in range(1, s["steps"] + 1):
        if (step-1) % s["check_every"] == 0:
            crop = bounds(render(delta.detach()).cpu().numpy())
        i = (step-1) % len(contents)
        current = margin(embedding(render(delta), crop), i)
        # Improve relative to the same training path in the parent, including
        # a gradient for margins that are already negative.
        loss = F.softplus((current - before[i] + .05) / .05) * .05
        loss = loss + s["spectral_weight"] * spectral_error(delta, terms)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(delta.grad).all():
            raise ValueError("Nonfinite margin gradient")
        opt.step()
        with torch.no_grad():
            delta.copy_(constrain(delta))
            if step % s["check_every"]:
                continue
            trial = delta
            for _ in range(15):
                trial = constrain(trial)
            pcm = torch.floor(render(trial) * 32768).clamp(-32768, 32767) / 32768
            samples = pcm.cpu().numpy()
            emb = embedding(pcm, bounds(samples))
            margins = torch.stack([margin(emb, j) for j in range(len(contents))])
            value = float(margins.max())
            spec = float(spectral_error(pcm[a:b] - clean, terms))
            gain = float(10 * torch.log10(full_power / (pcm-x).square().mean().clamp_min(1e-16)))
            if not np.isfinite([value, gain, spec]).all():
                raise ValueError("Nonfinite exported margin checkpoint")
            eligible = (value <= float(before.max()) - s["min_worst_margin_gain"]
                        and bool(((margins-before) <= s["max_path_margin_regression"]).all())
                        and spec <= 1 and gain >= s["min_snr_gain_db"] - .001)
            trace.append({"step": step, "margins": margins.tolist(), "snr_gain_db": gain,
                          "relative_spectral_error": spec, "eligible": eligible})
            if eligible and value < best_value:
                best, best_value, chosen = samples.copy(), value, step
    return best, {"initial_margins": before.tolist(), "trace": trace, "selected_step": chosen,
                  "fallback": chosen is None, "crop": [a, b]}
