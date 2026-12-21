"""Verify the paired pilot without loading speech models or accessing the network."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.summarize_expanded import report, verify
from vguard.run_state import file_sha256, write_json


def failures(score, owner):
    checks = {'speaker':score['asv_ge2e'] != owner, 'mos':score['mos_original'] < 3,
              'wer':score['wer_small_en'] > .1}
    return [key for key, failed in checks.items() if failed]


def audit(plan, rows):
    profiles = ('baseline', 'mix')
    expected = {(u, c, p) for u in plan['refs'] for c in plan['contents'] for p in profiles}
    by_key = {(r['utterance'], r['content'], r['profile']): r for r in rows}
    if len(by_key) != len(rows) or set(by_key) != expected:
        raise ValueError('Incomplete or duplicate paired observations')
    for row in rows:
        verify(row)
    results = {p: report([r for r in rows if r['profile'] == p]) for p in profiles}
    changes = {'gain': [], 'loss': [], 'both_pass': [], 'both_fail': [], 'ineligible': []}
    detail = []
    for u in plan['refs']:
        for c in plan['contents']:
            b, a = (by_key[u, c, p] for p in profiles)
            if b['original'] != a['original'] or b['clean_vc'] != a['clean_vc']:
                raise ValueError('Control mismatch')
            if not b['gates']['clean_full_quality_ok']:
                key = 'ineligible'
            else:
                old, new = (r['gates']['paper_full_screen'] for r in (b, a))
                key = ('both_pass' if new else 'loss') if old else ('gain' if new else 'both_fail')
            changes[key].append([u, c])
            owner = u.split('_')[0]
            detail.append({'reference':u,'content':c,'outcome':key,
                           'clean_vc_failed':failures(b['clean_vc'],owner),
                           **{row['profile']:{'reference_failed':failures(row['defended'],owner),
                                              'converted_failed':failures(row['protected_vc'],owner)}
                              for row in (b,a)}})
    b, a = results['baseline'], results['mix']
    advance = (a['full'][0] > b['full'][0] and a['strict'][0] >= b['strict'][0]
               and a['quality'] >= b['quality'] and a['mos'] >= b['mos'] - .05)
    return dict(summary=results, paired=changes, detail=detail, advance_to_larger_trial=advance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=Path('outputs/target_mix/pilot'))
    parser.add_argument('--export', type=Path)
    args = parser.parse_args()
    folder = args.folder
    plan = json.loads((folder/'plan.json').read_text(encoding='utf8'))
    rows = json.loads((folder/'results.json').read_text(encoding='utf8'))['rows']
    result = audit(plan, rows)
    if args.export:
        for row in rows:
            for key, variant, file in [('original','clean','reference'), ('clean_vc','clean',row['content']),
                                       ('defended',row['profile'],'reference'), ('protected_vc',row['profile'],row['content'])]:
                if file_sha256(folder/row['utterance']/variant/(file+'.wav')) != row[key]['sha256']:
                    raise ValueError('Audio digest mismatch')
                row[key] = {k:row[key][k] for k in ('sha256','asv_ge2e','mos_original','wer_small_en','cer_small_en','wer_english_small_en')}
        if audit(plan, rows) != result:
            raise ValueError('Reduced evidence differs from the run')
        write_json(args.export/'plan.json', plan)
        write_json(args.export/'results.json', {'rows': rows})
        write_json(args.export/'audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
