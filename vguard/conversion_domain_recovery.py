"""Experimental AdaIN defense with a classifier fitted in the conversion domain."""
import numpy as np
import torch
from torch.nn import functional as F

from .discriminant_recovery import EnrollmentDiscriminant, class_margin, fit_discriminant
from .joint_recovery import spectral_consistency
from .recovery import constrain_delta
from .staged_recovery import NativeFeatures


@torch.no_grad()
def fit_converted_classifier(model, enrolled, contents):
    """Fit only on converted enrollment features, with balanced class counts."""
    vectors, labels = [], []
    for index, references in enumerate(enrolled):
        for reference in references:
            identity = model.speaker_encoder(reference)
            for content in contents:
                embedding = model.speaker_encoder(model.decoder(content, identity))
                vectors.append(embedding.squeeze(0).cpu().numpy())
                labels.append(index)
    fitted = fit_discriminant(np.stack(vectors), labels, len(enrolled))
    device = next(model.parameters()).device
    return EnrollmentDiscriminant(fitted).to(device), fitted["enrollment_accuracy"]


def fit_content_classifiers(model, enrolled, contents):
    """Estimate margins within each content path instead of pooling paths."""
    fitted = [fit_converted_classifier(model, enrolled, [content]) for content in contents]
    return tuple(pair[0] for pair in fitted), [pair[1] for pair in fitted]


def refine_converted_margin(model, crop, initial, restore, attr, pp, projector, classifier,
                            owner, content_features, ctc, transcript, original_speaker, *, steps=192):
    """Evaluate quality proxies on rounded waveform blocks before accepting them."""
    device = next(model.parameters()).device
    clean = torch.as_tensor(crop, dtype=torch.float32, device=device)
    start = torch.as_tensor(initial, dtype=torch.float32, device=device)
    features = NativeFeatures(pp, attr).to(device)
    classifiers = classifier if isinstance(classifier, tuple) else (classifier,) * len(content_features)
    if not content_features or len(classifiers) != len(content_features):
        raise ValueError("Expected an identity classifier for each content path")

    def defense(wave):
        embedding = model.speaker_encoder(features(wave))
        margins = [class_margin(head(model.speaker_encoder(model.decoder(c, embedding))), owner).mean()
                   for head, c in zip(classifiers, content_features)]
        return torch.logsumexp(torch.stack(margins) / .25, dim=0) * .25

    @torch.no_grad()
    def check(wave):
        full = restore(wave)
        return {
            "defense": float(defense(wave)),
            "ctc": float(ctc.loss(full, pp["sample_rate"], transcript)),
            "identity": float(F.cosine_similarity(original_speaker(full), reference_embedding).mean()),
            "spectrum": float(spectral_consistency(clean, wave)),
        }

    with torch.no_grad():
        reference_embedding = original_speaker(restore(clean))
        baseline = check(start)
    best = start.clone()
    best_score = baseline["defense"]
    trace = []
    rate = .0002
    delta = (start - clean).clone().requires_grad_(True)
    for step in range(1, steps + 1):
        loss = defense(clean + delta)
        grad, = torch.autograd.grad(loss, delta)
        if not torch.isfinite(grad).all():
            raise ValueError("Nonfinite converted-domain gradient")
        with torch.no_grad():
            direction = grad / grad.square().mean().sqrt().clamp_min(1e-12)
            delta.copy_(constrain_delta(delta - rate * direction, clean, projector, 20., .1))
            if step % 16 == 0 or step == steps:
                for _ in range(20):
                    delta.copy_(constrain_delta(delta, clean, projector, 20., .1))
                rounded = (torch.floor((clean + delta) * 32768).clamp(-32768, 32767)
                           / 32768)
                scores = check(rounded)
                accepted = (scores["defense"] < best_score - 1e-6
                            and scores["ctc"] <= baseline["ctc"] + .01
                            and scores["identity"] >= baseline["identity"] - .005
                            and scores["spectrum"] <= baseline["spectrum"] + .03)
                if accepted:
                    best.copy_(rounded)
                    best_score = scores["defense"]
                else:
                    delta.copy_(best - clean)
                    rate = max(.000025, rate * .7)
                trace.append({"step": step, "accepted": bool(accepted), "scores": scores})
    return best.detach().cpu().numpy(), {"baseline": baseline, "trace": trace}
