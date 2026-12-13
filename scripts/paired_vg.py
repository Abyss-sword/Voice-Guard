"""Run the original VG objective on the frozen blind references."""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from sparse_trial import OUT, audio, read

base = OUT/'blind'
plan = read(OUT/'blind.json')


def run(part):
    import time
    import torch
    import librosa
    import soundfile as sf
    import numpy as np
    from vguard import attack
    from vguard.speaker import SpeakerRegistry
    from vguard.audio import restore_protected_crop, load_audio
    from vguard.masking import generate_th
    from vguard.run_state import file_sha256, utterance_seed, write_json
    from vguard.vc.adainvc import load_adainvc, convert
    try:
        from vguard.metrics.staged_1212 import StagedEvaluator
    except ImportError:
        from vguard.metrics.staged import StagedEvaluator
    torch.set_num_threads(1)
    parent=read(Path('docs/evidence/2026-11-09-discriminant-blend/protocol.json'))
    model, config, attr = load_adainvc('checkpoints/adain-vc-official','cuda')
    model.requires_grad_(False)
    pp=config['preprocess']
    sr=pp['sample_rate']
    kw={k:pp[k] for k in 'sample_rate preemph n_fft hop_length win_length n_mels ref_db max_db top_db'.split()}
    evaluator=StagedEvaluator(base/'vg'/f'cache{part}.json',asr_models=('small.en',))
    bank=np.load('outputs/registry_vc.npz',allow_pickle=True)
    registry=SpeakerRegistry(bank['embeddings'],list(bank['names'])).to('cuda')
    original=attack._stage2
    def count(*args, **kwargs):
        out=original(*args,**kwargs)
        rounds.append(out[2])
        return out
    attack._stage2=count
    for u in plan['references'][part::2]:
        work=base/'vg'/u
        work.mkdir(exist_ok=True)
        if (work/'result.json').exists():
            continue
        ref=OUT/'VCTK22'/u[:4]/(u+'.wav')
        assert file_sha256(ref)==plan['sha256'][ref.relative_to(OUT).as_posix()]
        target=parent['target_map'][u[:4]]
        adv=next(p for p in sorted((Path('data/VCTK22')/target).glob('*.wav'))
                 if p.stem not in plan['contents']+plan['references'])
        x=load_audio(ref,sr)
        crop,interval=librosa.effects.trim(x,top_db=pp['top_db'])
        th,peak=generate_th(crop,sr,pp['n_fft'],pp['hop_length'],pp['win_length'])
        rounds=[]
        torch.manual_seed(utterance_seed(plan['seed'],u))
        start=time.monotonic()
        a,b=plan['vg_steps']
        output=attack.voice_guard_attack(model,torch.from_numpy(crop),th,peak,
            torch.from_numpy(load_audio(adv,sr)),registry,u[:4],plan['eps'],a,b,attr=attr,progress=False,**kw)
        elapsed=time.monotonic()-start
        wav=work/'reference.wav'
        sf.write(wav,restore_protected_crop(x,crop,output['adv_wav'].numpy(),*interval),sr,subtype='PCM_16')
        row=dict(target=adv.stem,stage2=rounds,seconds=elapsed,ref=evaluator.score(wav,ref.with_suffix('.txt').read_text().strip()),vc={})
        for c in plan['contents']:
            dst=work/(c+'.wav')
            torch.manual_seed(utterance_seed(plan['seed'],u+':'+c))
            convert(model,config,attr,str(audio(c)),str(wav),str(dst),'cuda')
            row['vc'][c]=evaluator.score(dst,audio(c).with_suffix('.txt').read_text().strip())
        write_json(work/'result.json',row)
        print(u,rounds,round(elapsed),flush=True)


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        (base/'vg').mkdir(exist_ok=True)
        os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        jobs=[]
        for i in range(2):
            with (base/'vg'/f'{i}.log').open('a') as log:
                jobs.append(subprocess.Popen([sys.executable,'-u',__file__,str(i)],stdout=log,stderr=subprocess.STDOUT))
        if any([job.wait() for job in jobs]):
            raise RuntimeError('Check VG worker logs')
