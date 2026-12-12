"""Build the minimal, self-contained course inference bundle from the deployed project."""
import hashlib
import sys
import zipfile
from pathlib import Path

from preflight import SPEAKERS


def main():
    target=Path(sys.argv[1])
    target.parent.mkdir(parents=True,exist_ok=True)
    files=[Path('outputs/registry.npz'),Path('outputs/registry_vc.npz')]
    for folder, names in [('adain-vc-official',('attr.pkl','config.yaml','vctk_model.ckpt')),
                          ('ecapa-local',('classifier.ckpt','embedding_model.ckpt','hyperparams.yaml',
                                          'label_encoder.txt','mean_var_norm_emb.ckpt'))]:
        files.extend(Path('checkpoints')/folder/name for name in names)
    files.extend(sorted((Path('data/VCTK22')/s).glob('*.wav'))[0] for s in SPEAKERS)
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=2) as package:
        for p in files: package.write(p,p.as_posix())
        package.writestr('A036-SOURCES.txt', 'AdaIN-VC: https://github.com/jjery2243542/adaptive_voice_conversion\n'
            'ECAPA: https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb\n'
            'VCTK: Veaux, Yamagishi & MacDonald, CSTR VCTK, https://doi.org/10.7488/ds/2645\n'
            'https://creativecommons.org/licenses/by/4.0/ ; 22.05 kHz subset, one example per speaker; '
            'the two registries are derived from 30 utterances per speaker.\n')
    with zipfile.ZipFile(target) as package:
        if package.testzip():raise ValueError('CRC mismatch')
    print(target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':main()
