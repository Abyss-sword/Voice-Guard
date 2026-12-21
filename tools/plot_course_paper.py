"""Regenerate the A036 paper's paired and clustered analyses from frozen records."""
from pathlib import Path
import json, sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tools.summarize_expanded import verify,report,intervals
from tools.spectrum_report import exact_fallback,report as compare
base=root/'docs/evidence'; expanded=base/'2026-12-12-expanded'
old=base/'2026-11-09/cloud/course/2026-11-09'
out=root/'deliverables/latex/figures';out.mkdir(parents=True,exist_ok=True)
load=lambda p:json.loads(p.read_text(encoding='utf8'))
mpl.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':9,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.labelpad':2,'xtick.major.pad':2,'ytick.major.pad':2,'xtick.major.size':2,'ytick.major.size':2,'axes.edgecolor':'#53616A','axes.titleweight':'normal'})
teal='#00746A';ink='#203D55';rust='#B04B35';grey='#8796a4'
def save(fig,name):
    fig.savefig(out/(name+'.png'),dpi=380,bbox_inches='tight',pad_inches=.035,facecolor='white');plt.close(fig)
rows=load(expanded/'paired-scores.json')['rows']
for r in rows:verify(r)
summary=load(expanded/'combined.json');people=summary['by_speaker']
assert len({(i['utterance'],i['content']) for i in rows})==len(rows)==800
for spk,entry in people.items():
    result=report([r for r in rows if r['utterance'].startswith(spk+'_')]);assert result['full']==entry['full']
assert intervals(people)==summary['speaker_bootstrap_95']
assert report(rows)['full']==[132,213]
def collect(name):
    return {r['utterance']:r for r in load(old/('quality_new_'+name)/'summary.json')['rows'] if r['scale']==1}
b,p,c=[collect(k) for k in ('baseline','refined','refined_context_posthoc')]
assert b.keys()==p.keys()==c.keys() and len(p)==10
u=sorted(p);fig,axs=plt.subplots(1,3,figsize=(7.12,2.32),sharey=True)
for j,(key,label,factor,lim) in enumerate([('mask_exceed_fraction','(a) 超限时频点占比 (%)',100,[0,100]),('mos_defended','(b) 预测 MOS',1,[0,5]),('wer_defended','(c) 词错误率 (%)',100,[0,100])]):
    ax=axs[j];ax.set_axisbelow(True);ax.grid(axis='x',alpha=.3);ax.set_title(label,fontsize=9.5,pad=6)
    a,v=[np.array([g[k][key]*factor for k in u]) for g in (b,p)]
    print(key,a.mean(),v.mean(),'decrease/tied/increase',sum(v<a),sum(v==a),sum(v>a))
    ax.hlines(range(10),a,v,color='#a9b4bc',lw=1.2);ax.plot(a,range(10),'o',ms=4.3,color=rust,label='原始 VG');ax.plot(v,range(10),'D',mec=teal,mfc='white',ms=3.6,label='谱投影细化');ax.set_xlim(lim[0]-.04*lim[1],lim[1]*1.04);ax.set_yticks(range(10),u,fontsize=8);ax.set_ylim(9.6,-.6)
fig.subplots_adjust(wspace=.14);fig.legend(*axs[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,-.165),frameon=False,handletextpad=.2);save(fig,'paired')
trial=base/'spectrum-trial'
def batch(which):
    return exact_fallback(load(trial/f'feedback-{which}.json'),load(trial/f'feedback-{which}-audit.json')['choices'])
replay=batch('dev')+batch('extension');confirm=batch('confirm')
assert compare(replay)['after']['success']==157 and compare(confirm)['after']['success']==30
fig,ax=plt.subplots(figsize=(7.1,2.15));x=np.arange(len(people));labels=list(people)
win,total=np.array([people[s]['full'] for s in labels]).T
new=[sum(p['new']['paper_full_screen'] for r in replay if r['utterance'][:4]==s for p in r['pairs']) for s in labels]
ax.bar(x-.18,win,color='#8796a4',width=.34,label='快速谱投影');ax.bar(x+.18,new,color=teal,width=.34,label='加入合成反馈与筛选')
for i,(k,n) in enumerate(zip(new,total)):ax.text(i,max(win[i],k)+.42,f'{k}/{n}',ha='center',va='bottom',fontsize=7.7)
ax.set_xticks(x,[s[1:] for s in labels],fontsize=8);ax.set(xlim=(-.67,19.67),ylim=(0,21),ylabel='转换组数',xlabel='VCTK 说话人编号');ax.set_yticks(range(0,21,5));ax.legend(ncol=2,loc='upper right',frameon=False,bbox_to_anchor=(1,1.22),fontsize=8.5);save(fig,'speakers')
refs={r['utterance']:r for r in replay};fig,ax=plt.subplots(figsize=(3.32,2.03))
for flag,col,marker,lab in [(True,teal,'o','保护音合格'),(False,rust,'x','未通过')]:
    selected=[r['after'] for r in refs.values() if (r['after']['asv_ge2e']==r['utterance'][:4] and r['after']['mos_original']>=3 and r['after']['wer_small_en']<=.1)==flag];ax.scatter([r['mos_original'] for r in selected],[100*r['wer_small_en'] for r in selected],s=10,c=col,marker=marker,lw=.8,alpha=.78,label=lab)
ax.axvline(3,c=ink,lw=.8,ls='--');ax.axhline(10,c=ink,lw=.8,ls='--');ax.set_xlabel('保护音预测 MOS');ax.set_ylabel('词错误率 (%)');ax.legend(loc='upper left',frameon=False,fontsize=7.8,handletextpad=.12);save(fig,'quality')
print('WER0',sum(i['after']['wer_small_en']==0 for i in refs.values()),'quality',sum(i['after']['mos_original']>=3 for i in refs.values()))
fig,ax=plt.subplots(figsize=(3.32,1.9))
for i,(subset,label) in enumerate([(confirm,'新录音'),(batch('extension'),'后 160 条'),(batch('dev'),'开发样本')]):
    z=compare(subset);a,b=z['interval_pp'];v=100*len(z['gains'])/z['after']['eligible']-100*len(z['losses'])/z['after']['eligible']
    ax.plot([a,b],[i,i],lw=1.5,color=ink);ax.plot(v,i,'o',ms=5,color=teal);ax.text(v,i+.16,f'+{v:.2f}',ha='center',fontsize=8)
ax.axvline(0,color=grey,ls='--',lw=.8);ax.set_yticks([0,1,2],['新录音','后 160 条','开发样本']);ax.set(xlim=(-1,31),ylim=(-.35,2.6),xlabel='防护率差值（百分点）');ax.grid(axis='x',alpha=.15);save(fig,'gain')
from collections import defaultdict
channels=defaultdict(list)
for folder in old.glob('channels*'):
    if folder.is_dir():
        for r in load(folder/'summary.json')['rows']:channels[r['channel']].append(r)
for ch,rr in channels.items():print(ch,len(rr),sum(r['clean_vc_identity_ok'] for r in rr),sum(r['screened_quality_identity_ok'] for r in rr))
matrix=base/'2026-11-04/quality/p225_040_excess.npz'
if '--from-audio' in sys.argv:
    import soundfile as sf
    from vguard.masking import generate_th,perturbation_psd
    audio=root/'outputs/deploy/quality-evidence/outputs'
    def wave(path):
        v,sr=sf.read(path,dtype='float32');assert sr==24000;return v
    folder=audio/'cloud/main_vg/p225_040';clean=wave(folder/'original_trimmed.wav')
    cfg=dict(n_fft=2048,hop_length=300,win_length=1200)
    theta,m=generate_th(clean,24000,**cfg)
    def excess(path):
        return np.maximum(0,perturbation_psd(wave(path)-clean,**cfg,psd_max=m).T-theta)
    np.savez_compressed(matrix,baseline=excess(folder/'defended.wav'),projected=excess(audio/'quality/refine_dev_pcm16_eval/p225_040/scale_1/defended.wav'))
excesses=np.load(matrix,allow_pickle=False)
fig,axs=plt.subplots(1,2,figsize=(7.04,1.95),sharey=True)
pal=LinearSegmentedColormap.from_list('over',['#f1f6f6','#9bc9c6','#127875','#1d384e','#101d2a'])
for ax,f,title in zip(axs,['baseline','projected'],['(a) 原始 VG','(b) 谱投影细化']):
    exc=excesses[f]
    print(title,exc.mean(),(exc>0).mean(),np.max(exc.mean(axis=1)))
    im=ax.imshow(exc.T,aspect='auto',origin='lower',cmap=pal,vmin=0,vmax=60,extent=(-.00625,(len(exc)-.5)*.0125,0,12),interpolation='nearest');ax.set_title(title,fontsize=9);ax.set_xlabel('时间 (s)');ax.set_yticks([0,3,6,9,12]);ax.set_xticks([0,.2,.4,.6,.8])
axs[0].set_ylabel('频率 (kHz)');fig.subplots_adjust(wspace=.12);fig.colorbar(im,ax=axs,pad=.025,fraction=.04,aspect=20,extend='max').set_label('超限量 (dB)');save(fig,'excess')
