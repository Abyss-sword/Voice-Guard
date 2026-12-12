"""Independently verify expanded experiment counts from paired scores."""
from pathlib import Path
import json, sys, statistics
import random
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vguard.run_state import write_json, file_sha256


def read(p): return json.loads(p.read_text(encoding='utf8'))


def verify(row):
    who = row['utterance'].split('_')[0]
    def valid(x): return x['mos_original']>=3 and x['wer_small_en']<=.1
    clean, audio, vc = (row[key] for key in ('clean_vc','defended','protected_vc'))
    identity = clean['asv_ge2e']==who
    full = identity and valid(clean)
    keep = audio['asv_ge2e']==who and valid(audio)
    change = vc['asv_ge2e']!=who
    fail = change or not valid(vc)
    expected = dict(clean_identity_ok=identity,clean_full_quality_ok=full,protected_quality_ok=keep,
        strict_joint=identity and keep and change, paper_identity_screen=identity and keep and fail,
        paper_full_screen=full and keep and fail)
    if expected!=row['gates']: raise ValueError('Gate mismatch')


def report(rows):
    refs={r['utterance']:r for r in rows}
    if (len({r['defended']['sha256'] for r in rows})!=len(refs) or
        any(r['defended']!=refs[r['utterance']]['defended'] for r in rows)):
        raise ValueError('Reference mismatch')
    def count(key):return sum(r['gates'][key] for r in rows)
    outcomes=Counter()
    for r in rows:
        g=r['gates']
        if not g['clean_full_quality_ok']: continue
        if not g['protected_quality_ok']: outcomes['original_failed']+=1
        elif g['strict_joint']: outcomes['identity_changed']+=1
        elif g['paper_full_screen']: outcomes['quality_only']+=1
        else: outcomes['mimic_still_works']+=1
    return dict(utterances=len(refs),speakers=len({u.split('_')[0] for u in refs}),pairs=len(rows),
        full_outcomes=dict(outcomes),
        clean_mos_pass=sum(r['clean_vc']['mos_original']>=3 for r in rows),
        clean_wer_pass=sum(r['clean_vc']['wer_small_en']<=.10 for r in rows),
        english_normalized_clean_wer_pass=sum(r['clean_vc']['wer_english_small_en']<=.10 for r in rows),
        identity=sum(r['defended']['asv_ge2e']==u.split('_')[0] for u,r in refs.items()),
        quality=sum(r['gates']['protected_quality_ok'] for r in refs.values()),
        mos=statistics.mean(r['defended']['mos_original'] for r in refs.values()),
        wer=statistics.mean(r['defended']['wer_small_en'] for r in refs.values()),
        cer=statistics.mean(r['defended']['cer_small_en'] for r in refs.values()),
        strict=[count('strict_joint'),count('clean_identity_ok')],
        paper_identity=[count('paper_identity_screen'),count('clean_identity_ok')],
        full=[count('paper_full_screen'),count('clean_full_quality_ok')])


def intervals(by_speaker):
    rng=random.Random(20261212)
    people=list(by_speaker.values())
    draws={k:[] for k in ['full','strict','paper_identity']}
    for _ in range(5000):
        selected=rng.choices(people,k=len(people))
        for k,vector in draws.items():
            total=sum(row[k][1] for row in selected)
            if total: vector.append(sum(row[k][0] for row in selected)/total)
    result={}
    for k,vector in draws.items():
        if len(vector)<2: continue
        quantiles=statistics.quantiles(vector,n=40,method='inclusive')
        result[k]={'low':quantiles[0],'high':quantiles[-1],'valid_draws':len(vector)}
    return result


def main():
    base=ROOT/'outputs/expanded_20261212'
    target=ROOT/'docs/evidence/2026-12-12-expanded'
    label=sys.argv[1]
    if label=='development':
        sources=[base/'results.json']
        refs=read(base/'protocol.json')['references']
        profiles=['17','20']
    elif label in ('longdev','paperdev'):
        sources=[base/label/'results.json']
        refs=read(base/'protocol.json')['references']
        profiles=['20']
    else:
        splits=['validation','extension'] if label=='combined' else [label]
        sources=[base/split/f'part-{i}'/'results.json' for split in splits for i in range(4)]
        refs=[u for split in splits for u in read(base/(split+'.json'))['references']]
        if len(set(refs))!=len(refs):raise ValueError('Repeated references')
        profiles=['17','20'] if read(base/'final.json')['selected']==17 else ['20']
    contents=read(base/'protocol.json')['contents']
    rows=[r for p in sources for r in read(p)['rows']]
    expected=Counter((u,c,prof) for u in refs for c in contents for prof in profiles)
    if Counter((r['utterance'],r['content'],r['profile']) for r in rows)!=expected:
        raise ValueError('Unpaired, duplicate or incomplete records')
    for r in rows: verify(r)
    result={prof:report([r for r in rows if r['profile']==prof]) for prof in profiles}
    detail=dict(summary=result,sources={p.relative_to(base).as_posix():file_sha256(p) for p in sources})
    if label in ('validation','extension','combined'):
        samples=[r for r in rows if r['profile']=='20']
        owners=sorted({u.split('_')[0] for u in refs})
        detail['by_speaker']={s:report([r for r in samples if r['utterance'].startswith(s+'_')]) for s in owners}
        detail['by_content']={c:report([r for r in samples if r['content']==c]) for c in contents}
        detail['speaker_bootstrap_95']=intervals(detail['by_speaker'])
    if label in ('longdev','paperdev'):
        fast={(r['utterance'],r['content']):r for r in read(base/'results.json')['rows'] if r['profile']=='20'}
        detail['same_controls']=sum(r['clean_vc']['sha256']==fast[r['utterance'],r['content']]['clean_vc']['sha256'] for r in rows)
        detail['paired_gate_agreement']=sum(r['gates']['clean_full_quality_ok']==fast[r['utterance'],r['content']]['gates']['clean_full_quality_ok'] for r in rows)
        print(detail)
    write_json(target/(label+'.json'),detail)
    if label=='combined':
        audit=[]
        for row in sorted(rows,key=lambda r:(r['utterance'],r['content'],r['profile'])):
            item={k:row[k] for k in ('utterance','content','profile','gates')}
            for name in ('original','clean_vc','defended','protected_vc'):
                item[name]={k:row[name][k] for k in ('sha256','asv_ge2e','mos_original',
                            'wer_small_en','cer_small_en','wer_english_small_en')}
            audit.append(item)
        write_json(target/'paired-scores.json',dict(rows=audit))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
