"""Paired fast-budget AdaIN study. Run from project root, with separate dev and test manifests."""
from pathlib import Path
import argparse, json, sys, time
import numpy as np
import soundfile as sf
import torch, librosa

sys.path.insert(0, str(Path.cwd()))
from vguard.audio import load_audio, restore_protected_crop
from vguard.masking import generate_th
from vguard.metrics.staged import StagedEvaluator, gates
from vguard.run_state import file_sha256, utterance_seed, write_json
from vguard.staged_recovery import staged_recover
from vguard.vc.adainvc import convert, load_adainvc

ROOT = Path('outputs/expanded_20261212')
PARENT = Path('docs/evidence/2026-11-09-discriminant-blend/protocol.json')
read = lambda path: json.loads(path.read_text(encoding='utf8'))


def audio(u):
    name = Path(u.split('_')[0]) / (u + '.wav')
    extra = ROOT / 'VCTK22' / name
    return extra if extra.exists() else Path('data/VCTK22') / name


def summary(records):
    result = {}
    for name in sorted({r['profile'] for r in records}):
        subset = [r for r in records if r['profile'] == name]
        originals = {r['utterance']: r for r in subset}
        result[name] = dict(utterances=len(originals), pairs=len(subset),
            mos=float(np.mean([r['defended']['mos_original'] for r in originals.values()])),
            wer=float(np.mean([r['defended']['wer_small_en'] for r in originals.values()])),
            quality=sum(r['gates']['protected_quality_ok'] for r in originals.values()),
            **{key: sum(r['gates'][key] for r in subset) for key in subset[0]['gates']
               if key != 'protected_quality_ok'})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['development','validation','extension','longdev','paperdev'])
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--index',type=int,default=0)
    args = parser.parse_args()
    if not 0<=args.index<args.shards or args.split=='development' and args.shards!=1:
        parser.error('Invalid validation split')
    parent = read(PARENT)
    out = ROOT / args.split
    if args.shards>1: out=out/f'part-{args.index}'
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'protocol.json'
    refs = parent['development'][:6] if args.split in ('development','longdev','paperdev') else read(ROOT / (args.split+'.json'))['references']
    contents = parent['evaluation_contents']
    if len(set(refs)) != len(refs) or set(refs) & set(contents):
        raise ValueError('Cohort collision')
    profiles = [20, 17]
    if args.split in ('longdev','paperdev'):
        profiles = [20]
    elif args.split != 'development':
        source=read(ROOT / (args.split+'.json'))
        if set(refs)&set(parent['development']+parent['validation']): raise ValueError('Repeated references')
        refs=refs[args.index::args.shards]
        for u in refs:
            for path in (audio(u),audio(u).with_suffix('.txt')):
                if file_sha256(path)!=source['sha256'][path.relative_to(ROOT).as_posix()]:raise ValueError(u)
        dev = read(ROOT / 'development' / 'final.json')
        if dev['selected'] == 20:
            profiles = [20]
    longer = args.split=='longdev'
    protocol = dict(references=refs, contents=contents, profiles=profiles,
        strong_steps=1500 if longer else 300, conceal_steps=750 if longer else 200, seed=20261212, parent=file_sha256(PARENT),
        source=file_sha256(__file__), mode='fast native, full context; GE2E, MOSNet >=3, small.en WER <=10%',
        rule='Longer run must improve full successes without fewer strict or quality passes and MOS drop <=0.05' if longer else '17 dB only if more full successes, no fewer strict or quality passes and MOS drop <=0.05',
        inputs={str(p):file_sha256(p) for u in refs+contents for p in (audio(u),audio(u).with_suffix('.txt'))})
    if args.split=='paperdev':
        protocol['masking']='eq13 and eq17 offsets; retain masker selection'
        protocol['rule']='Require higher full successes without fewer strict or quality passes and MOS drop <=0.05'
    if manifest.exists() and read(manifest) != protocol:
        raise ValueError('Frozen manifest mismatch')
    if not manifest.exists(): write_json(manifest, protocol)
    for f in [parent['native_target_bank'], 'outputs/registry.npz','outputs/paper_quality/ge2e-registry.npz',
              'checkpoints/mosnet-original/cnn_blstm.h5','checkpoints/adain-vc-official/vctk_model.ckpt']:
        if file_sha256(f) != parent['assets'][f]: raise ValueError(f)
    torch.set_num_threads(1)
    start = time.monotonic()
    model, config, attr = load_adainvc('checkpoints/adain-vc-official','cuda')
    model.requires_grad_(False)
    pp = config['preprocess']
    sr = pp['sample_rate']
    evaluator = StagedEvaluator(out/'cache.json', asr_models=('small.en',))
    bank = np.load(parent['native_target_bank'])
    records = []
    for u in refs:
        work = out/u
        work.mkdir(exist_ok=True)
        if not (work/'rows.json').exists():
            run_case(work, u, model, config, attr, bank, parent, evaluator, protocol, sr, pp)
        rows = read(work/'rows.json')
        if len(rows)!=len(profiles)*len(contents): raise ValueError(u)
        records.extend(rows)
        status = dict(last=u, elapsed=round(time.monotonic()-start,1), summary=summary(records))
        write_json(out/'progress.json', status)
        print(json.dumps(status), flush=True)
    if args.split=='development':
        a,b=status['summary']['20'],status['summary']['17']
        status['selected']=17 if (b['paper_full_screen']>a['paper_full_screen'] and b['strict_joint']>=a['strict_joint']
            and b['quality']>=a['quality'] and b['mos']>=a['mos']-.05) else 20
    write_json(out/'results.json', {'rows':records})
    write_json(out/'final.json',status)


def run_case(work, u, model, config, attr, bank, parent, evaluator, protocol, sr, pp):
    full = load_audio(audio(u), sr)
    crop, interval = librosa.effects.trim(full, top_db=pp['top_db'])
    theta, psd = generate_th(crop, sr, pp['n_fft'], pp['hop_length'], pp['win_length'])
    if 'masking' in protocol:
        from tools.diagnose_masking_constants import constant_sensitivity
        theta = constant_sensitivity(theta, sr, pp['n_fft'])
    text = audio(u).with_suffix('.txt').read_text().strip()
    target = parent['target_map'][u.split('_')[0]]
    exemplars = bank['exemplars'][list(bank['names']).index(target)]
    rows = []
    controls = {}
    for profile in [None]+protocol['profiles']:
        output = work / ('clean' if profile is None else str(profile))
        output.mkdir(exist_ok=True)
        wav = output/'reference.wav'
        value = full
        if profile is not None:
            torch.manual_seed(utterance_seed(protocol['seed'],u))
            optimized, trace = staged_recover(model,crop,exemplars,[],theta,psd,attr,pp,
                strong_steps=protocol['strong_steps'],conceal_steps=protocol['conceal_steps'],
                final_snr_db=profile)
            value = restore_protected_crop(full,crop,optimized,*map(int,interval))
            write_json(output/'optimization.json',trace)
        sf.write(wav, value, sr, subtype='PCM_16')
        score = evaluator.score(wav, text)
        if profile is None: original = score
        for c in protocol['contents']:
            path = output/(c+'.wav')
            torch.manual_seed(utterance_seed(protocol['seed'],u+':'+c))
            convert(model,config,attr,str(audio(c)),str(wav),str(path),'cuda')
            converted = evaluator.score(path,audio(c).with_suffix('.txt').read_text().strip())
            if profile is None:
                controls[c] = converted
            else:
                rows.append(dict(utterance=u,content=c,profile=str(profile),original=original,
                    clean_vc=controls[c],defended=score,protected_vc=converted,
                    gates=gates(u,original,controls[c],score,converted)))
    write_json(work/'rows.json',rows)


if __name__=='__main__': main()
