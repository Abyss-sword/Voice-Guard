"""Match each scored reference to its WAV and each eligible control to the saved trial."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter

from spectrum_report import quality, report


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check(path, score):
    if hashlib.sha256(path.read_bytes()).hexdigest() != score['sha256']:
        raise ValueError('Waveform changed: '+str(path))


def verify(split, profile):
    work = Path('outputs/spectrum_trial')
    archive = work if split in ('fresh','confirm') else Path('outputs/expanded_20261212')
    trial = work/split/profile
    plan = read(archive/(split+'.json'))
    expected = set(plan['references'])
    contents = {'p225_003','p226_002','p227_002','p226_004'}
    tested = []
    choices = {}
    controls = []
    for record in sorted(trial.glob('part-*/*/paired.json')):
        target = record.parent
        u = target.name
        prev = archive/split/target.parent.name/u
        row = read(record)
        if u != row['utterance']:raise ValueError('Wrong reference')
        old = read(prev/'rows.json')
        if len(old)!=4 or {r['content'] for r in old}!=contents:raise ValueError('Missing control')
        check(target/'reference.wav',row['after'])
        check(prev/'20/reference.wav',row['before'])
        check(prev/'clean/reference.wav',old[0]['original'])
        equal=row['after']['sha256']==row['before']['sha256']
        pairs={p['content']:p for p in row['pairs']}
        for r in old:
            c=r['content']
            if r['defended']!=row['before'] or u!=r['utterance']:raise ValueError('Baseline mismatch')
            check(prev/'clean'/(c+'.wav'),r['clean_vc'])
            check(prev/'20'/(c+'.wav'),r['protected_vc'])
            if quality(r['clean_vc'],u[:4])!=(c in pairs):raise ValueError('Incorrect denominator')
            controls.append(dict(utterance=u,content=c,**{k:r['clean_vc'][k] for k in ('asv_ge2e','mos_original','wer_small_en','sha256')}))
            if c not in pairs:continue
            p=pairs[c]
            if p['before']!=r['protected_vc'] or p['control']!=r['clean_vc']:raise ValueError('Unpaired scores')
            check((prev/'20' if equal else target)/(c+'.wav'),p['after'])
        if (target/'decision.json').exists():choices[u]=read(target/'decision.json')
        tested.append(row)
    if {r['utterance'] for r in tested}!=expected:raise ValueError('Incomplete reference set')
    results=report(tested)
    results['selected']=dict(Counter(c['selected'] for c in choices.values()))
    results['controls_checked']=len(controls)
    print(json.dumps(results))
    (trial/'audit.json').write_text(json.dumps(dict(results=results,choices=choices,controls=controls),indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('split');parser.add_argument('profile')
    args=parser.parse_args();verify(args.split,args.profile)
