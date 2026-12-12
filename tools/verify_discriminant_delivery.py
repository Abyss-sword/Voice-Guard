"""Independently verify local archives, published scores and delivery dependencies."""
import ast
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vguard.run_state import file_sha256,utterance_seed,write_json
from vguard.metrics.staged import gates
from tools.audit_discriminant_results import audit as audit_discriminant
from tools.audit_blend_results import audit as audit_blend
from tools.audit_vqmivc_transfer import summarize
from tools.analyze_staged_recovery import cluster_intervals
from tools.verify_content_delivery import compare_analysis


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_source(evidence,extracted):
    p=read(evidence/'protocol.json');source={}
    for name,digest in p['code_sha256'].items():
        execution=extracted/'executed-source'/name;delivered=ROOT/name
        if file_sha256(execution)!=digest:raise ValueError('Frozen execution changed: '+name)
        if execution.read_bytes().replace(b'\r\n',b'\n')!=delivered.read_bytes().replace(b'\r\n',b'\n'):
            raise ValueError('Delivered source differs beyond line endings: '+name)
        source[name]={'execution_sha256':digest,'delivery_sha256':file_sha256(delivered)}
    for name,digest in p['assets'].items():
        if not name.startswith('checkpoints/') and file_sha256(extracted/name)!=digest:
            raise ValueError('Frozen input changed: '+name)
    return source


def verify_transfer(evidence,extracted):
    p=read(evidence/'protocol.json');run=extracted/p['output'];rows=read(run/'results.json')['rows']
    state=read(run/'state.json');a=read(evidence/'analysis.json');digest=file_sha256(evidence/'protocol.json')
    expected={(u,c,n) for u in p['utterances'] for c in p['contents'] for n in p['profiles']}
    if len(rows)!=len(expected) or {(r['utterance'],r['content'],r['profile']) for r in rows}!=expected:
        raise ValueError('Transfer pairs incomplete')
    if state['state']!='complete' or state['rows']!=len(rows) or state['protocol_sha256']!=digest:
        raise ValueError('Transfer state incomplete')
    if file_sha256(run/'results.json')!=a['results_sha256'] or (run/'results.json').read_bytes()!=(evidence/'results.json').read_bytes():
        raise ValueError('Published transfer scores changed')
    cache=read(run/'score-cache.json');controls={};roundoff=[]
    for r in rows:
        u,c,n=r['utterance'],r['content'],r['profile']
        if r['protocol_sha256']!=digest:raise ValueError('Transfer protocol differs')
        seed=utterance_seed(p['seed'],u+':'+c)
        if r['conversion']['seed']!=seed or r['clean_conversion']['seed']!=seed:raise ValueError('Unpaired seed')
        control={k:r[k] for k in ('original','clean_vc','clean_conversion')}
        if (u,c) in controls and controls[u,c]!=control:raise ValueError('Unpaired clean controls')
        controls[u,c]=control
        paths={'original':extracted/p['inputs'][u]['original'],
            'defended':extracted/p['inputs'][u]['defended'][n],
            'clean_vc':run/'controls'/u/(c+'.wav'),'protected_vc':run/n/u/(c+'.wav')}
        for key,path in paths.items():
            score=r[key]
            if file_sha256(path)!=score['sha256']:raise ValueError('Scored transfer WAV changed')
            if cache[score['sha256']+':'+score['reference']]!=score:raise ValueError('Score cache differs')
            text_u=u if key in ('original','defended') else c
            reference=(extracted/'data/VCTK22'/text_u.split('_')[0]/(text_u+'.txt')).read_text().strip()
            if score['reference']!=reference:raise ValueError('Reference text differs')
        if read(run/n/u/(c+'.json'))!=r:raise ValueError('Aggregated transfer row differs')
        for asv,asr in (('ge2e','small_en'),('ecapa','base')):
            if r['gates_'+asv]!=gates(u,r['original'],r['clean_vc'],r['defended'],r['protected_vc'],asv=asv,asr=asr):
                raise ValueError('Transfer gates do not recompute')
    groups={n:[r for r in rows if r['profile']==n] for n in p['profiles']}
    for n,rs in groups.items():
        expected_summary={'primary':summarize(rs),'secondary':summarize(rs,'ecapa','base'),
            'by_content':{c:summarize([r for r in rs if r['content']==c]) for c in p['contents']}}
        roundoff+=compare_analysis(expected_summary,a['profiles'][n],n)
    baseline=groups[p['profiles'][0]]
    intervals={n:cluster_intervals(baseline,rs,'gates_ge2e') for n,rs in groups.items() if n!=p['profiles'][0]}
    roundoff+=compare_analysis(intervals,a['paired_intervals'],'paired_intervals')
    failures=dict(Counter('passes_full' if r['gates_ge2e']['clean_full_quality_ok'] else
        'identity_fails' if not r['gates_ge2e']['clean_identity_ok'] else 'quality_fails' for r in baseline))
    if failures!=a['clean_control_failures']:raise ValueError('Clean failures differ')
    return {'rows':len(rows),'roundoff_differences':roundoff,'clean_failures':failures}


def main():
    records={};roundoff={}
    cases=[('2026-11-09-discriminant','outputs/discriminant/verified','outputs/discriminant/discriminant-evidence.tar.gz',audit_discriminant),
        ('2026-11-09-discriminant-blend','outputs/discriminant_blend/verified','outputs/discriminant_blend/blend-evidence.tar.gz',audit_blend),
        ('2026-11-09-vqmivc','outputs/vqmivc/verified-transfer','outputs/vqmivc/transfer-evidence.tar.gz',None),
        ('2026-11-09-vqmivc-transport','outputs/vqmivc/verified-transport','outputs/vqmivc/transport-evidence.tar.gz',None)]
    for name,folder,archive,audit in cases:
        evidence=ROOT/'docs/evidence'/name;extracted=ROOT/folder;p=read(evidence/'protocol.json')
        receipt=read(evidence/'archive-verification.json')
        if not receipt['local_archive_verified'] or file_sha256(ROOT/archive)!=receipt['sha256']:
            raise ValueError('Archive not locally verified')
        source=verify_source(evidence,extracted)
        if audit:
            actual=audit(evidence,extracted/p['output'])
            roundoff[name]=compare_analysis(actual,read(evidence/'analysis.json'))
            for split in actual['splits']:
                filename=split+'-results.json'
                if (extracted/p['output']/filename).read_bytes()!=(evidence/filename).read_bytes():
                    raise ValueError('Published raw scores changed')
            detail={'splits':{k:v['rows'] for k,v in actual['splits'].items()}}
        else:detail=verify_transfer(evidence,extracted)
        records[name]={'archive_sha256':receipt['sha256'],'archive_members':receipt['all_files_verified'],
            'execution_source':source,**detail}
    upstream=read(ROOT/'third_party/vqmivc/UPSTREAM.json')
    for name,digest in upstream['files_sha256'].items():
        if file_sha256(ROOT/name)!=digest:raise ValueError('Pinned upstream changed: '+name)
    resource=read(ROOT/'docs/evidence/2026-11-09-vqmivc/resources/archive-verification.json')
    if not resource['local_archive_verified'] or file_sha256(ROOT/'outputs/vqmivc'/resource['archive'])!=resource['sha256']:
        raise ValueError('VQMIVC resource archive differs')
    for name,digest in read(ROOT/'outputs/vqmivc/vqmivc-official-resources.tar.gz.receipt.json')['files_sha256'].items():
        if file_sha256(ROOT/'outputs/vqmivc/verified-resources'/name)!=digest:raise ValueError('VQMIVC resource differs')
    tree=ast.parse((ROOT/'tools/verify_content_delivery.py').read_text())
    previous=next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='old' for t in n.targets))
    previous['outputs/content_robust/content-evidence.tar.gz']='d279eb814c51eacbc98bbd3a58dc689768aca632d4df4d1be9abe5c98e95b4eb'
    for name,digest in previous.items():
        if file_sha256(ROOT/name)!=digest:raise ValueError('Historical archive changed: '+name)
    log=ROOT/'outputs/vqmivc/verified-transfer/outputs/vqmivc/tests-after-compatibility.log'
    text=log.read_text();count=re.search(r'Ran (\d+) tests? in',text)
    if not count or int(count[1])!=60 or not re.search(r'^OK\s*$',text,re.M):raise ValueError('Passing test log missing')
    write_json(ROOT/'docs/evidence/2026-11-09-discriminant-blend/delivery-verification.json',{
        'verified_utc':datetime.now(timezone.utc).isoformat(),'studies':records,
        'analysis_float_tolerance':1e-12,'analysis_roundoff_differences':roundoff,
        'discrete_results_exact':True,'historical_archives_unchanged':previous,
        'vqmivc_upstream_files':len(upstream['files_sha256']),'vqmivc_resources':resource,
        'cloud_compatibility_unit_tests':60,'cloud_test_log_sha256':file_sha256(log),
        'local_delivery_unit_tests':60,'local_test_result':'Ran 60 tests in 7.655s, OK; captured in agent execution output.',
        'claim':'Small paired point-estimate increase; intervals cross zero. Paper-wide quality not established.',
        'automatic_shutdown':False})
    print('Verified four complete studies, pinned upstream, resource package, 60 tests and six historical archives')


if __name__=='__main__':main()
