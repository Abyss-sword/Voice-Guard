"""Package the two expanded cohorts and their development controls without model/audio files."""
from pathlib import Path
import zipfile
import json
from hashlib import sha256

root=Path(__file__).resolve().parents[1]
folder=root/'outputs/expanded_20261212'
evidence=root/'docs/evidence/2026-12-12-expanded'
files=[root/'docs/35_扩样验证.md',root/'tools/prepare_expanded.py',root/'tools/summarize_expanded.py',
       root/'scripts/expanded_validation.py', root/'vguard/run_state.py',root/'tools/package_expanded_review.py']
files.append(root/'tools/verify_expanded_audio.py')
files.extend(evidence.glob('*.json'))
files.extend(folder.glob('*.py'))
files.extend(folder/f for f in ['validation.json','extension.json','protocol.json','final.json','results.json'])
for name in ['longdev','paperdev']:
    files.extend(folder/name/f for f in ['results.json','protocol.json','final.json'])
for split in ['validation','extension']:
    for i in range(4):
        files.extend(folder/split/f'part-{i}'/f for f in ['results.json','protocol.json'])
if len(json.loads((evidence/'paired-scores.json').read_text())['rows'])!=800:
    raise ValueError('Expected 800 held-out pairs')
target=root/'deliverables/VoiceGuard-20261212-扩样复核.zip'
manifest={p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest() for p in files}
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
    for name in sorted(manifest):archive.write(root/name,name)
    archive.writestr('SHA256SUMS.txt',''.join(f'{manifest[name]}  {name}\n' for name in sorted(manifest)))
with zipfile.ZipFile(target) as archive:
    for name,digest in manifest.items():
        if sha256(archive.read(name)).hexdigest()!=digest:raise ValueError(name)
print(len(files),target.stat().st_size,sha256(target.read_bytes()).hexdigest())
