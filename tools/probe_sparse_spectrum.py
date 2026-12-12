"""Offline diagnostic: which coefficients carry the original AdaIN feature shift?"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vguard.run_state import file_sha256, write_json
from vguard.masking import generate_th, perturbation_psd
from vguard.staged_recovery import NativeFeatures
from vguard.vc.adainvc import get_spectrograms, load_adainvc, normalize


def sensitivity(model, features, x, spectrum, direction, cfg):
    # Integrate the derivative w.r.t. a real multiplier on each complex bin.
    z = torch.from_numpy(spectrum)
    window = torch.hann_window(cfg['win_length'])
    score = torch.zeros_like(z.real)
    for step in range(8):
        scale = torch.full_like(score, (step + .5)/8, requires_grad=True)
        delta = torch.istft(z * scale, window=window, length=len(x), **cfg)
        embedding = model.speaker_encoder(features(torch.from_numpy(x) + delta))
        score += torch.autograd.grad((embedding * direction).sum(), scale)[0] / 8
    return score.detach().numpy()


def main():
    torch.set_num_threads(2)
    pilot = ROOT/'outputs/target_mix/pilot'
    plan = json.loads((pilot/'plan.json').read_text(encoding='utf8'))
    model, config, attr = load_adainvc(str(ROOT/'checkpoints/adain-vc-official'), 'cpu')
    pp = config['preprocess']
    cfg = {k: pp[k] for k in ('n_fft','win_length','hop_length')}
    features = NativeFeatures(pp, attr)

    @torch.no_grad()
    def encode(path):
        mel, _ = get_spectrograms(str(path), **pp)
        return model.speaker_encoder(torch.from_numpy(normalize(mel, attr)).T.unsqueeze(0))

    rows = []
    with TemporaryDirectory() as tmp:
        for u in plan['refs']:
            folder = pilot/u
            rec = next(r for r in json.loads((folder/'rows.json').read_text(encoding='utf8')) if r['profile']=='baseline')
            clean, defended = [folder/tag/'reference.wav' for tag in ('clean','baseline')]
            if any(file_sha256(p)!=rec[k]['sha256'] for p,k in [(clean,'original'),(defended,'defended')]):
                raise ValueError('Reference audio changed')
            x, sr = sf.read(clean, dtype='float32')
            y, other_sr = sf.read(defended, dtype='float32')
            assert sr == other_sr == pp['sample_rate'] and x.shape == y.shape
            crop,(l,r) = librosa.effects.trim(x, top_db=pp['top_db'])
            d = (y-x)[l:r]
            z = librosa.stft(d, pad_mode='reflect', **cfg)
            power = np.abs(z)**2
            origin = encode(clean)
            shift = encode(defended)-origin
            if shift.norm() < 1e-7:
                raise ValueError('Indeterminate direction')
            influence = sensitivity(model, features, crop, z, shift, cfg)
            theta, peak = generate_th(crop, sr, **cfg)

            def excess(delta):
                db = perturbation_psd(delta, psd_max=peak, **cfg).T
                return float((db > theta).mean())

            baseline_excess = excess(d)

            def measure(delta):
                v = x.copy()
                v[l:r] += delta
                if np.abs(v).max() > 1:
                    raise ValueError('Clipping would confound comparison')
                path = Path(tmp)/'probe.wav'
                sf.write(path, v, sr, subtype='PCM_16')
                change = encode(path)-origin
                exported = sf.read(path, dtype='float32')[0][l:r] - crop
                return (float((change*shift).sum()/shift.square().sum()), excess(exported),
                        float(np.dot(exported, exported)/np.dot(d,d)))

            for ratio in (.1,.2):
                k = int(ratio*z.size)
                for name, score in [('power',power),('influence',influence)]:
                    chosen = np.argpartition(score.ravel(), -k)[-k:]
                    mask = np.zeros_like(power, dtype=bool)
                    mask.flat[chosen] = True
                    sparse = librosa.istft(z*mask, length=len(d), **cfg)
                    gain = np.linalg.norm(sparse)/np.linalg.norm(d)
                    proj, over, energy = measure(sparse)
                    dense, dense_over, dense_energy = measure(d*gain)
                    assert abs(energy-dense_energy)<.001
                    rows.append(dict(utterance=u, method=name, fraction=ratio,
                        stft_energy=float(power[mask].sum()/power.sum()),wave_energy=energy,
                        projected_shift=proj, matched_dense_shift=dense, exceed=over,
                        baseline_exceed=baseline_excess, matched_exceed=dense_over))
    means = []
    for name in ('power','influence'):
        for ratio in (.1,.2):
            selected = [r for r in rows if r['method']==name and r['fraction']==ratio]
            means.append(dict(method=name, fraction=ratio, **{k:float(np.mean([r[k] for r in selected]))
                for k in ('stft_energy','wave_energy','projected_shift','matched_dense_shift',
                          'baseline_exceed','exceed','matched_exceed')}))
    write_json(ROOT/'outputs/target_mix/sparse_probe.json', dict(means=means,rows=rows))
    print(json.dumps(means,indent=2))


if __name__ == '__main__':
    main()
