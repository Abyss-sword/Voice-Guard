"""Select a privacy target from enrollment only, without scoring generated audio."""
import numpy as np


def choose_target(names, exemplars, speaker, original_target):
    names = list(map(str, names))
    bank = np.asarray(exemplars, dtype=np.float32)
    if (bank.ndim != 3 or min(bank.shape) == 0 or len(names) != len(bank)
            or len(set(names)) != len(names) or len(names) < 4 or not np.isfinite(bank).all()):
        raise ValueError('Expected finite, nonempty enrollment examples for at least four speakers')
    if speaker == original_target or speaker not in names or original_target not in names:
        raise ValueError('Expected two different registered speakers')
    centers = bank.mean(axis=1)
    dist = np.linalg.norm(centers - centers[names.index(speaker)], axis=1)
    ordered = sorted((j for j, n in enumerate(names) if n != speaker), key=lambda j: (-dist[j], names[j]))
    original = names.index(original_target)
    if dist[original] >= .8 * dist[ordered[0]]:
        return bank[original], [original_target]
    # Each speaker has equal weight. Never choose a weaker mean than the existing target.
    indices = ordered[:3]
    mixture = bank[indices].reshape(-1, bank.shape[-1])
    if np.linalg.norm(mixture.mean(0) - centers[names.index(speaker)]) <= dist[original]:
        return bank[original], [original_target]
    return mixture, [names[j] for j in indices]
