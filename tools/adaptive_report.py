"""Aggregate independently scored candidates and verify exact baseline fallback."""
import json
from pathlib import Path
import sys
from collections import Counter
from spectrum_report import report, exact_fallback


def read(p):
    return p.read_text(encoding='utf8')


def replay_development(data):
    for row in data:
        s = row['selection']
        if s['accepted'] and s['value'] >= s['old']['value'] - .08:
            s['accepted'] = False
            row['after'] = row['before']
            for p in row['pairs']:
                p.update(after=p['before'],new=p['old'])
    return data


def summarize(data):
    result = report(data)
    shifts = Counter(u[:4] for u,c in result.pop('gains'))
    result['gains'] = sum(shifts.values())
    shifts.subtract(u[:4] for u,c in result['losses'])
    result['losses'] = len(result['losses'])
    result['speaker_delta'] = dict(sorted(shifts.items()))
    return dict(result,accepted=sum(r['selection']['accepted'] for r in data))


def evaluate(rows, archive, cutoff):
    for split in ('dev','extension','confirm'):
        if split not in rows:
            continue
        data = json.loads(read(archive/f'feedback-{split}.json'))
        audit = json.loads(read(archive/f'feedback-{split}-audit.json'))
        old = {r['utterance']:r for r in exact_fallback(data,audit['choices'])}
        assert sorted(old)==sorted(r['utterance'] for r in rows[split])
        for row in rows[split]:
            a = old[row['utterance']]
            decision = audit['choices'][row['utterance']]
            s = row['selection']
            assert s['old']==decision['candidates'][decision['selected']]
            risk = s['old']['value']
            eligible = risk >= -.15
            if eligible:
                assert abs(s['db'] - min(5,max(2,4+12*risk))) < 1e-7
                eligible = s['keep'] > max(.04,s['old']['keep']-.085)
            if eligible:
                assert len(s['probes'])==2
                assert abs(.6*max(s['probes'])+.2*sum(s['probes'])-s['value'])<1e-7
                eligible = s['value'] < risk-cutoff
            assert eligible == s['accepted']
            assert a['after']==row['before']
            assert [(p['content'],p['control'],p['after']) for p in a['pairs']]==[(p['content'],p['control'],p['before']) for p in row['pairs']]
            if not row['selection']['accepted']:
                assert row['after']==row['before'] and all(p['before']==p['after'] for p in row['pairs'])
    if 'dev' in rows and 'extension' in rows:
        rows['combined'] = rows['dev']+rows['extension']
    return {s:summarize(data) for s,data in rows.items()}


if __name__=='__main__':
    path = Path(sys.argv[1])
    if path.name in ('adaptive1','adaptive2'):
        rows = [json.loads(read(x)) for x in sorted(path.glob('p*/result.json'))]
        print(json.dumps(rows))
    else:
        records = {p.stem:json.loads(read(p)) for p in path.glob('*.json') if p.stem in ('dev','extension','confirm')}
        if path.name.endswith('-adaptive2'):
            records['dev'] = replay_development(json.loads(read(path.parent/'2026-12-13-adaptive1/dev.json')))
        if not records:
            raise ValueError('No experiment results')
        cutoff = .08 if path.name.endswith('-adaptive2') else .025
        print(json.dumps(evaluate(records,Path('docs/evidence/spectrum-trial'),cutoff),indent=2))
