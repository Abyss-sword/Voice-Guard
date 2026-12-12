"""Paired local pilot for a change in enrollment target selection only."""
import argparse
import json
from pathlib import Path
import re
import sys
import time

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.expanded_validation import audio, read, summary
from vguard.audio import load_audio, restore_protected_crop
from vguard.masking import generate_th
from vguard.metrics.staged import StagedEvaluator, gates
from vguard.run_state import file_sha256, utterance_seed, write_json
from vguard.staged_recovery import staged_recover
from vguard.target_mix import choose_target
from vguard.vc.adainvc import convert, load_adainvc

BASE = Path('outputs/expanded_20261212')
PARENT = Path('docs/evidence/2026-11-09-discriminant-blend/protocol.json')
SEED = 20261212


def pilot_refs(people):
    used = set()
    for path in [*Path('docs/evidence').rglob('*protocol*.json'), BASE/'validation.json', BASE/'extension.json']:
        used.update(re.findall(r'p\d{3}_\d{3}', path.read_text(encoding='utf8')))
    refs = []
    for speaker in people:
        pool = [p.stem for p in (BASE/'VCTK22'/speaker).glob('*.wav')
                if int(p.stem.split('_')[1]) > 84 and p.stem not in used and p.with_suffix('.txt').exists()]
        refs.append(min(pool, key=lambda u: utterance_seed(SEED, 'pilot:'+u)))
    return refs


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--out', type=Path, default=Path('outputs/target_mix/pilot'))
    args = parser.parse_args()
    out = args.out
    torch.set_num_threads(args.threads)
    parent = read(PARENT)
    name = parent['native_target_bank']
    path = Path(name) if Path(name).is_file() else Path('outputs/staged_recovery/remote')/name
    for item in [name,'outputs/paper_quality/ge2e-registry.npz','checkpoints/mosnet-original/cnn_blstm.h5',
                 'checkpoints/adain-vc-official/vctk_model.ckpt','checkpoints/adain-vc-official/config.yaml',
                 'checkpoints/adain-vc-official/attr.pkl']:
        if file_sha256(path if item == name else item) != parent['assets'][item]:
            raise ValueError('Unexpected asset: '+item)
    with np.load(path) as bank:
        names, vectors = list(map(str,bank['names'])), bank['exemplars']
    targets = {}
    for speaker, original in sorted(parent['target_map'].items()):
        _, mix = choose_target(names,vectors,speaker,original)
        if mix != [original]:
            targets[speaker] = {'baseline':[original], 'mix':mix}
    plan = out/'plan.json'
    refs = read(plan)['refs'] if plan.exists() else pilot_refs(targets)
    contents = ['p226_004','p227_002']
    protocol = dict(refs=refs,targets=targets,contents=contents,device=args.device,threads=args.threads,
        seed=SEED,steps=[300,200],snr_db=20, rule='Require more full wins, no loss in strict count or reference passes, mean MOS loss <=0.05.',
        hashes={str(p):file_sha256(p) for p in [Path(__file__).relative_to(ROOT),PARENT,Path('vguard/target_mix.py'),Path('vguard/staged_recovery.py'),
             *[q for u in refs+contents for q in [audio(u),audio(u).with_suffix('.txt')]]]})
    if plan.exists() and read(plan)!=protocol:
        raise ValueError('Pilot inputs changed. Use another output directory.')
    write_json(plan,protocol)
    print('Fixed pilot:', refs, contents, flush=True)
    model,config,attr=load_adainvc('checkpoints/adain-vc-official',args.device)
    pp=config['preprocess'];sr=pp['sample_rate']
    evaluator=StagedEvaluator(out/'scores.json',device=args.device,asr_models=('small.en',))
    records=[]
    for u in refs:
        then=time.monotonic();folder=out/u;result=folder/'rows.json'
        if not result.is_file():
            full=load_audio(audio(u),sr)
            crop,bounds=librosa.effects.trim(full,top_db=pp['top_db'])
            th,psd=generate_th(crop,sr,pp['n_fft'],pp['hop_length'],pp['win_length'])
            pair={};rows=[]
            for tag in ('clean','baseline','mix'):
                work=folder/tag;work.mkdir(exist_ok=True,parents=True)
                wav=work/'reference.wav'
                if not wav.exists():
                    value=full
                    if tag!='clean':
                        bank_ids=targets[u[:4]][tag]
                        bank_vectors=np.concatenate([vectors[names.index(s)] for s in bank_ids])
                        torch.manual_seed(utterance_seed(SEED,u))
                        protected,trace=staged_recover(model,crop,bank_vectors,[],th,psd,attr,pp,
                            strong_steps=300,conceal_steps=200,final_snr_db=20.)
                        value=restore_protected_crop(full,crop,protected,*bounds)
                        write_json(work/'trace.json',trace)
                    sf.write(wav,value,sr,subtype='PCM_16')
                score=evaluator.score(wav,audio(u).with_suffix('.txt').read_text().strip())
                if tag=='clean': original=score
                for c in contents:
                    vc=work/(c+'.wav')
                    if not vc.exists():
                        torch.manual_seed(utterance_seed(SEED,u+':'+c))
                        convert(model,config,attr,str(audio(c)),str(wav),str(vc),args.device)
                    converted=evaluator.score(vc,audio(c).with_suffix('.txt').read_text().strip())
                    if tag=='clean':
                        pair[c]=converted
                    else:
                        rows.append(dict(utterance=u,content=c,profile=tag,original=original,
                            clean_vc=pair[c],defended=score,protected_vc=converted,
                            gates=gates(u,original,pair[c],score,converted)))
                print(u,tag,round(time.monotonic()-then,1),'s',flush=True)
            write_json(result,rows)
        records.extend(read(result))
        totals=summary(records)
        write_json(out/'progress.json',totals)
        print(u,totals,flush=True)
    write_json(out/'results.json',dict(rows=records))


if __name__=='__main__':
    run()
