"""Restore the checked A036 demo bundle and run the course adapter."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://121.36.97.231/downloads/VoiceGuard-A036.zip'
SHA = 'b3ba15f216ee5cfe07811e984ba1281db923c643c13194a93a307eade451e47a'


def restore(archive):
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix('.part')
        print('Downloading A036 model bundle (120 MB)...', flush=True)
        with urlopen(URL, timeout=120) as src, partial.open('wb') as dst:
            shutil.copyfileobj(src, dst)
        if hashlib.sha256(partial.read_bytes()).hexdigest() != SHA:
            raise ValueError('Model download failed verification')
        partial.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError('Unexpected bundle: '+str(archive))
    with ZipFile(archive) as z:
        for name in z.namelist():
            dest = (ROOT/name).resolve()
            if ROOT not in dest.parents: raise ValueError(name)
            if dest.exists():
                if dest.read_bytes()!=z.read(name):raise FileExistsError('Different local file: '+name)
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src, dest.open('xb') as dst:shutil.copyfileobj(src,dst)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle',type=Path,default=ROOT/'outputs/VoiceGuard-A036.zip')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--port',type=int,default=8020)
    args=ap.parse_args()
    restore(args.bundle.resolve())
    os.chdir(ROOT)
    subprocess.run([sys.executable,'platform/service/adapter.py','--model-dir','checkpoints/adain-vc-official',
        '--registry','outputs/registry.npz','--attack-registry','outputs/registry_vc.npz',
        '--vctk','data/VCTK22','--device',args.device,'--host','127.0.0.1','--port',str(args.port)],check=True)


if __name__=='__main__':main()
