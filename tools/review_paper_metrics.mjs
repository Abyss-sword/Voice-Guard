// Retrospective re-scoring only. Keep the original model and each validation cohort separate.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
const docs=fileURLToPath(new URL('../docs/',import.meta.url));
const load=name=>JSON.parse(fs.readFileSync(docs+'evidence/2026-11-09'+name+'.json','utf8'));
const early=load('/report-data').new_utterance_quality.baseline.rows;
const count=(rows,fn)=>rows.filter(fn).length;
const ratio=(x,n)=>n?`${x}/${n} (${(100*x/n).toFixed(1)}%)`:'N/A';
const rows=load('-quality/archived-paper-criteria').rows.filter(r=>r.group==='quality_new_baseline');
assert.equal(early.length,rows.length);
const lines=['# Voice Guard：论文判据与历史样本复核','','本次从保存的逐条得分重新判定，没有新生成音频。原始 VG、后续原生基线和固定混合方案分别报告。',
'','## 早期原始 VG：10 条新句','','| 录音 | 原音 WER | 早期 MOS | 原版 MOSNet 重评 | 未保护合成音 WER | 对照身份正确 |','|---|---:|---:|---:|---:|---|'];
const pct=n=>(n*100).toFixed(2)+'%';
for(const r of rows){
  const old=early.find(o=>o.utterance===r.utterance);
  assert.equal(old.audio_sha256,r.mos_original['1_defended'].sha256);
  assert.equal(old.wer_defended,r.protected_wer);
  lines.push(`| ${r.utterance} | ${pct(r.protected_wer)} | ${old.mos_defended.toFixed(3)} | ${r.mos_original['1_defended'].score.toFixed(3)} | ${pct(r.clean_vc_wer)} | ${r.clean_identity_ok?'是':'否'} |`);
}
lines.push('',`保护原音 WER 超过 10%：${count(rows,r=>r.protected_wer>.1)}/${rows.length}。未保护合成音 WER 超过 10%：${count(rows,r=>r.clean_vc_wer>.1)}/${rows.length}。仅要求对照身份正确时，按式 10 的破坏条件重算：${ratio(count(rows,r=>r.paper_structure_identity_screen),count(rows,r=>r.clean_identity_ok))}。要求对照全部合格时：${ratio(count(rows,r=>r.paper_structure_full_screen),count(rows,r=>r.clean_full_quality_ok))}。`);
const cohorts=['staged/final','joint','joint-anchored','content-robust','discriminant-blend'];
const pooled=[];
function stats(label,data,asr='small_en'){
  const identity=x=>x.clean_vc.asv_ge2e===x.utterance.split('_')[0];
  const good=x=>x.mos_original>=3 && x['wer_'+asr]<=.1;
  const full=x=>identity(x)&&good(x.clean_vc);
  const ok=x=>good(x.defended)&&x.defended.asv_ge2e===x.utterance.split('_')[0];
  const changed=x=>x.protected_vc.asv_ge2e!==x.utterance.split('_')[0];
  const disrupted=x=>changed(x)||!good(x.protected_vc);
  const strict=x=>identity(x)&&ok(x)&&changed(x);
  const loose=x=>identity(x)&&ok(x)&&disrupted(x);
  const complete=x=>full(x)&&ok(x)&&disrupted(x);
  for(const x of data){
    for(const k of ['defended','clean_vc','protected_vc']){
      assert(Number.isFinite(x[k]['wer_'+asr])&&Number.isFinite(x[k].mos_original)&&x[k].asv_ge2e);
    }
    if(asr==='small_en')for(const [key,test] of Object.entries({strict_joint:strict,paper_identity_screen:loose,paper_full_screen:complete}))assert.equal(test(x),x.gates_ge2e[key]);
  }
  const n=count(data,identity),m=count(data,full);
  const unique=new Set(data.map(x=>x.utterance));
  lines.push(`| ${label} | ${unique.size} | ${data.length} | ${ratio(count(data,strict),n)} | ${ratio(count(data,loose),n)} | ${ratio(count(data,complete),m)} |`);
  return {full,complete};
}
lines.push('','## 五批原生基线记录和同批混合对照','','GE2E、原版 MOSNet、Whisper small.en。各列都要求保护原音保留身份、MOS ≥ 3、WER ≤ 10%。严格身份列只看合成音身份改变。式 10 列允许身份改变、MOS 或 WER 失格三者之一。前两列只检查未保护合成音身份，最后一列还检查其音质和内容。','','| 批次 | 参考句 | 配对 | 严格身份 | 式 10，筛身份 | 式 10，筛全部 |','|---|---:|---:|---:|---:|---:|');
for(const cohort of cohorts){
  const group=load('-'+cohort+'/validation-results').rows;
  const native=group.filter(x=>x.profile==='native_emb_snr20');
  assert(native.length);
  stats(cohort,native);
  pooled.push(...native);
  if(cohort==='discriminant-blend'){
    const blend=group.filter(x=>x.profile==='lda_blend50');
    assert.equal(native.length,blend.length);
    const small=stats('同批固定混合',blend);
    const base=stats('同批固定混合，改用 Whisper base',blend,'base');
    const both=blend.filter(x=>small.full(x)&&base.full(x));
    const overlap=`两种转写模型共同认可的未保护对照共 ${both.length} 组。限定这批样本，small.en 与 base 的完整防护分别为 ${ratio(count(both,small.complete),both.length)} 和 ${ratio(count(both,base.complete),both.length)}。两次评分使用同一批音频，不能把换评分器后的百分比变化视为算法提升。`;
    lines.push('',overlap,'','| 其他统计 | 参考句 | 配对 | 严格身份 | 式 10，筛身份 | 式 10，筛全部 |','|---|---:|---:|---:|---:|---:|');
  }
}
assert.equal(new Set(pooled.map(x=>x.utterance+':'+x.content)).size,pooled.length);
assert.equal(new Set(pooled.map(x=>x.original.sha256+':'+x.clean_vc.sha256)).size,pooled.length);
stats('原生基线历史汇总',pooled);
const speakers=new Set(pooled.map(x=>x.utterance.split('_')[0]));
lines.push('',`汇总覆盖 ${speakers.size} 位注册说话人。每个参考句搭配的内容数不同，按配对计数。同一人有多条录音，批次协议也不同。这里只复核历史基线，不代表原始 VG 或混合方法新增盲测。`, '',
'## 与论文对齐的范围','','原论文第 5 节与表 2 使用 20 人各 100 句，白盒 VG 防护率 80.06%。式 9 至 11 区分原音可用和转换失效。论文写明筛除零扰动转换失败样本，但未给出可逐条复核的清单。本项目将 10% 内容阈值按 WER 上限实现，并列出两种对照筛法。模型权重、验证集、失真区间和评分细节不能假定等价。', '',
'来源：refs/voiceguard_ijcai23.pdf；docs/evidence/2026-11-09/report-data.json、2026-11-09-quality/archived-paper-criteria.json 和各批次 validation-results.json。复算：node tools/review_paper_metrics.mjs。');
fs.writeFileSync(docs+'34_论文指标与历史样本复核.md',lines.join('\n')+'\n');
console.log(lines.filter(x=>x.includes(' / ')||x.includes('%)')||x.startsWith('汇总')).join('\n'));
