"""Ship just the CPU checks and their score archives."""
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root=Path(__file__).resolve().parents[1]
target=root/'outputs/VoiceGuard-20261213-四组复核.zip'
target.parent.mkdir(parents=True, exist_ok=True)
files=[root/'tools'/name for name in ('paired_report.py','adaptive_report.py','spectrum_report.py')]
for key in ('37','38','39'):
    files.extend((root/'docs').glob(key+'_*.md'))
for key in ('spectrum-trial','2026-12-13-adaptive1','2026-12-13-adaptive2','2026-12-13-blind'):
    files.extend((root/'docs/evidence'/key).glob('*.json'))
with ZipFile(target,'w',ZIP_DEFLATED) as z:
    sums=[]
    for f in sorted(files):
        rel=f.relative_to(root).as_posix()
        z.write(f,rel)
        sums.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+rel)
    z.writestr('SHA256SUMS.txt','\n'.join(sums)+'\n')
    z.writestr('README.txt','Python 3.10+\npython tools/paired_report.py\npython tools/adaptive_report.py docs/evidence/2026-12-13-adaptive2\n')
with ZipFile(target) as z:
    assert z.testzip() is None
print(target, target.stat().st_size)
