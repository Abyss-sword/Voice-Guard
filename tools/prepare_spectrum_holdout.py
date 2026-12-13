"""Freeze a disjoint 20-speaker, 40-reference repeat before candidate selection."""
import json
from pathlib import Path
import re
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vguard.run_state import file_sha256, utterance_seed, write_json


def main():
    base=ROOT/'outputs/expanded_20261212'
    out=ROOT/'outputs/spectrum_trial'
    split='confirm' if '--confirm' in sys.argv else 'fresh'
    if '--blind' in sys.argv:
        split='blind'
    files=[*(ROOT/'docs/evidence').glob('**/*protocol*.json'),base/'validation.json',base/'extension.json',
           ROOT/'outputs/target_mix/pilot/plan.json']
    used=set()
    if split=='confirm':files.append(out/'fresh.json')
    if split=='blind':
        files.extend([out/'fresh.json',out/'confirm.json'])
    for file in files:
        used.update(re.findall(r'p\d{3}_\d{3}',file.read_text(encoding='utf8')))
    pool=[]
    for speaker in sorted((base/'VCTK22').iterdir()):
        choices=[p for p in speaker.glob('*.wav') if p.stem not in used and int(p.stem[5:])>84 and p.with_suffix('.txt').is_file()]
        seed=20261213 if split=='blind' else 20261212
        pool.append(sorted(choices,key=lambda p:utterance_seed(seed,'spectrum-confirm:'+p.stem))[:2])
    refs=[pair[i] for i in (0,1) for pair in pool]
    hashes={p.relative_to(base).as_posix():file_sha256(p) for ref in refs for p in [ref,ref.with_suffix('.txt')]}
    prior={v for label in ('validation','extension') for v in json.loads((base/(label+'.json')).read_text())['sha256'].values()}
    if split=='confirm':prior.update(json.loads((out/'fresh.json').read_text())['sha256'].values())
    if split=='blind':
        for key in ('fresh','confirm'):
            prior.update(json.loads((out/(key+'.json')).read_text())['sha256'].values())
    waves={v for k,v in hashes.items() if k.endswith('.wav')}
    assert len(waves)==len(refs)==40 and not prior.intersection(waves)
    plan=dict(references=[p.stem for p in refs],sha256=hashes,contents=['p226_002','p227_002','p225_003','p226_004'],
              rule='Full rate improvement >=5 pp with more identity changes among full controls, no reference pass loss, mean MOS loss <=0.05 and WER increase <=0.5 pp. Otherwise keep baseline.')
    if split=='blind':
        plan.update(seed=20261212,selection_seed=20261213,vg_steps=[300,200],eps=.05,adaptive_cutoff=.08)
    write_json(out/(split+'.json'),plan)
    with tarfile.open(out/(split+'.tar.gz'),'w:gz') as tar:
        for k in hashes:tar.add(base/k,arcname=k)
        tar.add(out/(split+'.json'),arcname=split+'.json')
    print(len(waves),file_sha256(out/(split+'.json')))


if __name__=='__main__':main()
