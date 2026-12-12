"""Pick unobserved VCTK references by ID only, package just those inputs for ECS."""
from pathlib import Path
import hashlib, json, re, tarfile, sys
from collections import Counter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from tools.preflight import SPEAKERS
from vguard.run_state import file_sha256, write_json

out = root / 'outputs/expanded_20261212'
prior = set()
for p in (root / 'docs/evidence').rglob('*.json'):
    if '2026-12-12' not in str(p):
        prior.update(re.findall(rb'p\d{3}_\d{3}', p.read_bytes()))
prior = {u.decode() for u in prior}
groups = {}
for speaker in SPEAKERS:
    folder = out/'VCTK22'/speaker
    files = sorted(folder.glob('*.wav'))
    if len(files) != 115 or not all(p.with_suffix('.txt').exists() for p in files): continue
    ids = [p.stem for p in files[30:] if p.stem not in prior]
    groups[speaker] = sorted(ids, key=lambda u: hashlib.sha256(('1212:' + u).encode()).digest())
print('Unused by speaker:', {s:len(ids) for s,ids in groups.items()})
if len(groups) != 20: sys.exit(0)
for name, indices in [('validation',range(2)), ('extension',range(2,10))]:
    refs = [groups[s][idx] for idx in indices for s in SPEAKERS]
    if prior.intersection(refs) or len(set(refs))!=len(refs): raise ValueError('overlap')
    files = [out/'VCTK22'/u.split('_')[0]/(u+ext) for u in refs for ext in ['.wav','.txt']]
    data = dict(references=refs, counts=dict(Counter(u[:4] for u in refs)),
        selection='SHA256(1212:<id>); first 115, skip first 30 and prior evidence IDs; by speaker',
        sha256={p.relative_to(out).as_posix():file_sha256(p) for p in files})
    path=out/(name+'.json')
    if path.exists() and json.loads(path.read_text())!=data: raise ValueError('already frozen')
    write_json(path,data)
    with tarfile.open(out/(name+'.tar.gz'),'w:gz') as tar:
        for p in files+[path]:tar.add(p,arcname=p.relative_to(out).as_posix())
    print(name,len(refs),file_sha256(path))
