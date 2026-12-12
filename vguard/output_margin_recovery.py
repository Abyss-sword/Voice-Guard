"""Warm-start a protected waveform while preserving converted-output disruption."""
import librosa
import torch
from torch.nn import functional as F

from .joint_recovery import WaveformReconstructor, spectral_consistency
from .masking import MaskingProjection, generate_th
from .recovery import constrain_delta
from .staged_recovery import NativeFeatures

PROFILE = "output_margin"
CONTENTS = ("p238_013", "p236_016", "p240_019")
SETTINGS = {
    "steps": 160,
    "check_every": 20,
    "learning_rate": .00012,
    "gradient_iterations": 2,
    "snr_gain_db": .25,
    "target_margin_gain": .01,
    "max_path_regression": .005,
    "protected_similarity_loss": .005,
    "spectral_guard": .03,
}
RAW_PROFILE = "output_margin_raw"
RAW_SETTINGS = {**SETTINGS, "steps": 60, "check_every": 15, "training_gl_iterations": 16,
                "normalize_decoder_input": False}


def output_margin_recovery(model, original, previous, contents, registry, own, pp, attr, surrogate,
                           *, settings=RAW_SETTINGS):
    """Return a fixed-step candidate or the exact PCM16 warm start."""
    if original.ndim != 1 or previous.shape != original.shape or not contents:
        raise ValueError("Expected paired mono waveforms and content paths")
    device = next(model.parameters()).device
    x, start = [torch.as_tensor(w, dtype=torch.float32, device=device)
                for w in (original, previous)]
    s = settings

    def bounds(wave):
        return tuple(map(int, librosa.effects.trim(wave, top_db=pp["top_db"])[1]))

    a, b = bounds(original)
    clean = x[a:b]
    initial = start[a:b] - clean
    params = {k: pp[k] for k in ("n_fft", "hop_length", "win_length")}
    theta, psd = generate_th(original[a:b], pp["sample_rate"], **params)
    projector = MaskingProjection(theta, psd, **params, margin_db=0.).to(device)
    features = NativeFeatures(pp, attr).to(device)
    reconstructor = WaveformReconstructor(pp, attr,
                                           gradient_iterations=s["gradient_iterations"]).to(device)
    training_gl = s.get("training_gl_iterations", pp["n_iter"])
    train_synth = (reconstructor if training_gl == pp["n_iter"] else
                   WaveformReconstructor({**pp, "n_iter": training_gl}, attr,
                                         gradient_iterations=s["gradient_iterations"]).to(device))
    registry = F.normalize(torch.as_tensor(registry, dtype=torch.float32, device=device), dim=-1)
    if registry.ndim != 2 or not 0 <= own < registry.shape[0]:
        raise ValueError("Invalid ECAPA registry")

    def render(delta):
        return torch.cat((x[:a], clean + delta, x[b:]))

    def embed(wave, interval):
        value = model.speaker_encoder(features(wave[slice(*interval)]))
        return F.normalize(value, dim=-1) if s.get("normalize_decoder_input", True) else value

    def identity_margin(embedding):
        similarities = embedding @ registry.T
        own_score = similarities[..., own]
        others = torch.cat((similarities[..., :own], similarities[..., own + 1:]), -1)
        return (own_score - others.max(-1).values).mean()

    def decoded_margin(embedding, content, synth):
        converted = synth(model.decoder(content, embedding))
        if not s.get("normalize_decoder_input", True):
            _, interval = librosa.effects.trim(converted.detach().cpu().numpy())
            converted = converted[slice(*map(int, interval))].clamp(-1, 1 - 1 / 32768)
            # Match PCM16 forward values while retaining the waveform derivative.
            converted = converted + (torch.floor(converted * 32768) / 32768 - converted).detach()
        return identity_margin(surrogate(converted))

    with torch.no_grad():
        warm_surrogate = surrogate(start)
        warm_embedding = embed(start, bounds(previous))
        before = torch.stack([decoded_margin(warm_embedding, c, reconstructor) for c in contents])
        train_before = (before if train_synth is reconstructor else
                        torch.stack([decoded_margin(warm_embedding, c, train_synth) for c in contents]))
        warm_native_margin = identity_margin(warm_surrogate)
        initial_power = initial.square().mean().clamp_min(1e-16)
        total_power = (start - x).square().mean().clamp_min(1e-16)
        budget = float(10 * torch.log10(clean.square().mean() / initial_power)) + s["snr_gain_db"]
        warm_spectral = spectral_consistency(clean, clean + initial)

    def constrain(delta):
        return constrain_delta(delta, clean, projector, budget, .1)

    delta = constrain(initial).detach().requires_grad_(True)
    optimizer = torch.optim.Adam([delta], lr=s["learning_rate"])
    best, best_value, chosen, trace = previous.copy(), float(before.max()), None, []
    for step in range(1, s["steps"] + 1):
        if (step - 1) % s["check_every"] == 0:
            interval = bounds(render(delta.detach()).cpu().numpy())
        index = (step - 1) % len(contents)
        protected = render(delta)
        margin = decoded_margin(embed(protected, interval), contents[index], train_synth)
        target = train_before[index] - s["target_margin_gain"]
        defense = F.softplus((margin - target) / .02) * .02
        protected_ecapa = F.normalize(surrogate(protected), dim=-1)
        preserve = F.relu(1 - F.cosine_similarity(protected_ecapa, warm_surrogate)).mean()
        native_margin = identity_margin(protected_ecapa)
        preserve = preserve + F.relu(warm_native_margin - native_margin).mean()
        quality = spectral_consistency(clean, clean + delta)
        loss = defense + 5 * preserve + .05 * quality
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if delta.grad is None or not torch.isfinite(delta.grad).all():
            raise ValueError("Nonfinite output-margin gradient")
        torch.nn.utils.clip_grad_norm_([delta], 1.)
        optimizer.step()
        with torch.no_grad():
            delta.copy_(constrain(delta))
            if step % s["check_every"]:
                continue
            trial = delta
            for _ in range(20):
                trial = constrain(trial)
            pcm = torch.floor(render(trial) * 32768).clamp(-32768, 32767) / 32768
            samples = pcm.cpu().numpy()
            candidate_embedding = embed(pcm, bounds(samples))
            margins = torch.stack([decoded_margin(candidate_embedding, c, reconstructor) for c in contents])
            candidate_surrogate = F.normalize(surrogate(pcm), dim=-1)
            similarity = float(F.cosine_similarity(candidate_surrogate, warm_surrogate).mean())
            native_margin_value = float(identity_margin(candidate_surrogate).mean())
            spectral = float(spectral_consistency(clean, pcm[a:b]))
            gain = float(10 * torch.log10(total_power /
                                         (pcm - x).square().mean().clamp_min(1e-16)))
            value = float(margins.max())
            eligible = (value <= float(before.max()) - s["target_margin_gain"]
                        and bool(((margins - before) <= s["max_path_regression"]).all())
                        and similarity >= 1 - s["protected_similarity_loss"]
                        and native_margin_value >= float(warm_native_margin.mean()) - .005
                        and spectral <= float(warm_spectral) + s["spectral_guard"]
                        and gain >= s["snr_gain_db"] - .001)
            trace.append({"step": step, "margins": margins.tolist(),
                          "snr_gain_db": gain, "protected_similarity": similarity,
                          "native_margin": native_margin_value, "spectral": spectral,
                          "eligible": eligible})
            if eligible and value < best_value:
                best, best_value, chosen = samples.copy(), value, step
    return best, {
        "initial_margins": before.tolist(),
        "warm_spectral": float(warm_spectral),
        "warm_native_margin": float(warm_native_margin.mean()),
        "snr_budget_db": budget,
        "trace": trace,
        "selected_step": chosen,
        "fallback": chosen is None,
        "crop": [a, b],
    }
