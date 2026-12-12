// Editable 14-slide course handoff using frozen result summaries.
import fs from 'node:fs/promises';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const root = path.resolve('.');
const runtime = process.env.RUNTIME_NODE_MODULES;
const skill = process.env.PRESENTATIONS_SKILL_DIR;
if (!runtime || !skill) throw new Error('Set bundled runtime and presentation skill paths');
const {Presentation, PresentationFile} = await import(pathToFileURL(path.join(runtime, '@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const {finalizePresentation} = await import(pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')).href);
const facts = JSON.parse(await fs.readFile('docs/evidence/2026-11-28-submission/facts.json', 'utf8'));
const stage = path.join(root, 'outputs/submission/slides');
const final = path.join(root, process.argv[2] || 'deliverables/final-2026-11-28/Voice_Guard_9分钟最终汇报.pptx');
await fs.mkdir(stage, {recursive:true});
await fs.mkdir(path.dirname(final), {recursive:true});
const p = Presentation.create({slideSize:{width:1280, height:720}});
const font = 'Microsoft YaHei';
const colors = {ink:'#172C40', muted:'#536476', accent:'#217A78', red:'#B23A48'};
const timings = [15,25,45,45,35,35,45,55,40,45,30,50,30,45];
if(timings.reduce((a,b)=>a+b,0)!==540) throw new Error('Expected a 9-minute talk');
const notes = [];
const nativeTables = [];
function text(s, value, x, y, width, height, size=28, color=colors.ink, bold=false) {
  const shape=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width,height},fill:'none',line:{fill:'none',width:0}});
  shape.text=value;
  shape.text.style={typeface:font,fontSize:size,color,bold};
  return shape;
}
function slide(title, talk, source) {
  const s=p.slides.add(); s.background.fill='#FFFFFF';
  const n=p.slides.items.length;
  text(s,title,66,40,1148,76,42,colors.ink,true);
  text(s,`${n} / 14`,1135,674,80,26,17,colors.muted);
  const speaker=n<=7?'张书瑞':'石锐杰';
  s.speakerNotes.text=`建议讲述人：${speaker}。建议用时 ${timings[n-1]} 秒。\n${talk}\n\n资料来源：${source}`;
  notes.push(`## 第 ${n} 页 ${title}\n\n建议讲述人：${speaker}。建议用时 ${timings[n-1]} 秒。\n\n${talk}\n\n来源：${source}\n`);
  return s;
}
function table(s, values, {y=155,height=360,widths,fontSize=25}={}) {
  nativeTables.push(p.slides.items.length);
  const t=s.tables.add({rows:values.length,columns:values[0].length,left:66,top:y,width:1148,height,values,...(widths?{columnWidths:widths}:{})});
  t.borders.assign({fill:'#D8E0E6',width:1,style:'solid'});
  t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({textStyle:{typeface:font,fontSize,color:colors.ink},margins:{left:12,right:12,top:10,bottom:10}});
  t.cells.block({row:0,column:0,rowCount:1,columnCount:values[0].length}).assign({fill:'#E8F1F0',textStyle:{typeface:font,fontSize,bold:true,color:colors.accent}});
  return t;
}
function image(s, filename, x, y, width, height) {
  s.images.add({blob:readFileSync(path.join(root,filename)),contentType:'image/png',alt:path.basename(filename),fit:'contain',position:{left:x,top:y,width,height}});
}
const baseline=facts.baseline, candidate=facts.candidate;
const fraction=(row,key)=>`${row[key].successes}/${row[key].denominator}`;
let s=slide('Voice Guard', '我们完成了时域主动防御复现、配对控制实验和华为云系统接入。今天重点报告一个独立验证的有限提升，并说明质量门槛、负结果和在线演示范围。组号尚未分配，成员信息已经确认。', 'docs/30_最终课程报告.md');
text(s,'语音隐私主动防御\n复现与质量验证',66,177,1148,188,62,colors.ink,true);
text(s,'A036 语音识别与合成课程大作业',68,418,1100,46,28,colors.accent);
text(s,'石锐杰 2665（组长）    张书瑞 1984',68,491,1100,48,29);
text(s,'组号尚未分配    2026 年 11 月 28 日',68,573,1100,40,24,colors.muted);

s=slide('研究问题与复现范围','语音转换把内容语音和目标参考的身份组合。我们希望保护后的参考仍然可用，同时难以复制目标声纹。官方公开资源不完整，所以使用可获取权重并明确差异。本项目属于抽样复现，不能据此宣布重现论文总体性能。','Voice Guard IJCAI 2023；docs/30_最终课程报告.md §1');
text(s,'保护原音的可用性与转换端的身份防护需要同时检验',66,160,1148,82,34,colors.accent,true);
table(s,[['输入','提供的信息'],['目标参考 x','说话人特征'],['内容音频 t','要合成的新句子'],['保护参考 x + delta','在保持原音可用的条件下干扰身份复制']],{y:280,height:270,widths:[350,798],fontSize:27});
text(s,'数据、权重、评估器与论文存在差异，结论限于本组实验条件。',66,602,1148,56,24,colors.muted);

s=slide('核心方法','可微特征把嵌入目标传回波形。公开代码采用二倍 epsilon 的双曲正切参数化，第一阶段优化说话人嵌入，第二阶段联合掩蔽损失并搜索权重。3000和1500是阶段预算，第二阶段有多轮。论文和公开代码的掩蔽常数差异单独诊断，历史冻结实现不改写。','vguard/features.py；vguard/masking.py；vguard/attack.py；docs/19_原生判别间隔与参数差异诊断.md');
text(s,'delta = 2 epsilon tanh(w)',66,159,1148,58,34,colors.accent,true);
text(s,'Lvc = MSE(Es(H(x + delta)), Es(H(y)))\n         - 0.1 MSE(Es(H(x + delta)), Es(H(x)))',66,261,1148,110,29);
text(s,'Lmask = mean(ReLU(PSD(delta) - theta(x)))',66,412,1148,58,31);
text(s,'第一阶段嵌入优化，第二阶段联合 Lvc + c Lmask',66,516,1148,66,29);
text(s,'保留 c 搜索语义，掩蔽约束仍需最终质量与转录检查。',66,614,1148,42,23,colors.muted);

s=slide('成功条件与独立评估','保护原音首先要保留身份并通过MOS和WER门槛。严格身份联合只计转换身份改变，完整联合则允许转换音质或转录失格。两者的干净控制分母不同，必须同时报告。最终主结果使用GE2E、原版MOSNet和small.en，它们不参与候选优化和逐句接受。','vguard/metrics/staged.py；docs/30_最终课程报告.md §3');
table(s,[['检查','条件与意义'],['保护原音合格','目标身份保持，预测 MOS >= 3，WER <= 10%'],['严格身份联合','干净转换身份合格，保护后转换身份改变'],['完整联合','干净转换身份与质量合格，保护后转换任一失格'],['独立评分','GE2E、原版 MOSNet、Whisper small.en']],{height:360,widths:[310,838],fontSize:25});
text(s,'MOSNet 是预测分。后续 GE2E 主结果与早期 ECAPA 结果分开比较。',66,572,1148,70,25,colors.muted);

s=slide('初始复现与消融','首轮比较原始VG、去掩蔽、嵌入、反馈和端到端对照。原VG虽然有两对身份变化，但联合质量全部失败。去掩蔽进一步损害原音，说明只看身份变化不足以判断防护。此组使用历史评估配置，不能与后面新队列直接排名。','docs/evidence/2026-11-09/report-data.json；docs/04_报告.md §4');
table(s,[['方法','筛选后身份成功','联合成功'],['VG','2/4','0/4'],['VG 去掩蔽','2/4','0/4'],['emb','1/4','1/4'],['fb','0/4','0/4'],['e2e','1/4','1/4']],{height:390,widths:[310,419,419],fontSize:25});
text(s,'四档 epsilon 扫描和全部失败结果保留。',66,595,1148,48,27,colors.muted);

s=slide('早期质量改善的迁移边界','在五条固定语句上，谱投影继续优化明显改善预测MOS和WER。但冻结十个新句时，两法联合均为零比八。裁剪控制定位了一部分轻声丢词，但内容修复仍不足以建立联合防护。这些负结果促使我们转向原生判别间隔。','docs/12_质量改进实验.md；docs/evidence/2026-11-09/report-data.json');
image(s,'docs/figures/2026-11-09/01_quality_comparison.png',66,145,1148,370);
text(s,'五句预测 MOS 1.397 到 3.192，WER 62.76% 到 5.71%',66,548,1148,48,29,colors.accent,true);
text(s,'固定新十句：两法联合均为 0/8，开发收益未形成稳定迁移。',66,613,1148,44,24,colors.red);

s=slide('原生判别间隔与固定混合','原生嵌入的普通距离混合了人物差异和公共分量。我们用注册语音拟合带收缩的LDA，优化本人相对其他人的间隔。原预算候选改善计数却未过MOS容忍门槛。随后独立冻结三个全局混合比例，只在开发集选出50%，再评估唯一预留候选。','docs/evidence/2026-11-09-discriminant-blend/protocol.json；selection.json；extension-decision.json');
text(s,'20 位人物的注册录音拟合收缩 LDA',66,157,1148,58,33,colors.accent,true);
text(s,'优化本人相对最相似其他人的判别间隔\n加入内容和原音质量代理检查',66,254,1148,110,31);
text(s,'统一波形混合\nbaseline + lambda * (candidate - baseline)',66,414,1148,110,30);
text(s,'开发比较 25%、50%、75%，选择一个全局系数后冻结验证。',66,586,1148,64,25,colors.muted);

s=slide('完整独立验证','这一页是最终最重要的配对结果。20条预留参考各搭配四个内容，两法共享干净控制。完整联合从14比23到15比23，严格身份从44比69到46比69。保护原音质量都是18比20，身份19比20。MOS略降，不能把小样本点估计提升说成稳定优势。','docs/evidence/2026-11-09-discriminant-blend/analysis.json；validation-results.json');
table(s,[['指标','同句基线','固定 50% 混合'],['完整联合',fraction(baseline,'paper_full_screen')+'（60.9%）',fraction(candidate,'paper_full_screen')+'（65.2%）'],['严格身份联合',fraction(baseline,'strict_joint')+'（63.8%）',fraction(candidate,'strict_joint')+'（66.7%）'],['原音质量合格','18/20','18/20'],['原音预测 MOS',baseline.protected_mos_mean.toFixed(3),candidate.protected_mos_mean.toFixed(3)],['原音 WER','0.42%','0.42%']],{height:390,widths:[388,380,380],fontSize:25});
text(s,'20 条预留参考，80 个配对。两法原音身份保持均为 19/20。',66,595,1148,55,25,colors.muted);

s=slide('配对改进的不确定性','完整联合净增一个配对，严格身份净增两个。按十位人物整组重采样5000次，两个差值区间都跨过零。重复内容配对有关联，也不能消除多轮方法探索的选择影响。我们保留候选结论和原生基线默认，不宣称总体稳定提高。','docs/evidence/2026-11-09-discriminant-blend/analysis.json paired_comparisons');
image(s,'docs/figures/final-2026-11-28/paired-uncertainty.png',66,156,1148,350);
text(s,'完整联合新增 2 对、失去 1 对，严格身份新增 3 对、失去 1 对。',66,548,1148,52,27);
text(s,'两个描述性 95% 差值区间均跨零，尚未建立稳定收益。',66,615,1148,42,26,colors.red);

s=slide('后续探索保留负结果','后续方案尝试在减少扰动的同时保住转换端防护。开发时出现过28比39，但没有通过预设的MOS增益门槛。更强的频谱清理提高SNR却降低防护。输出波形分差首版也失败，修正版只有前向校验。我们按研究内配对报告这些结果，开发计数不替代独立验证。','docs/21_论文质量续研.md；docs/24_转换特征约束.md；docs/25_多尺度频谱清理.md；docs/27_输出波形分差.md');
table(s,[['研究','同研究内完整联合','判断'],['内容监督新句','10/22，10/22','未建立独立收益'],['转换表征放大开发','25/39 到 28/39','未过质量增益门槛'],['多尺度清理开发','28/39 到 25/39','能量降低但防护退步'],['输出波形分差首版','28/39 到 23/39','未过筛选']],{height:350,widths:[350,350,448],fontSize:24});
text(s,'开发和验证的角色随研究变化，跨研究的百分比不直接排名。',66,579,1148,65,25,colors.muted);

s=slide('VQMIVC 的干净转换瓶颈','迁移验证先要让干净转换成立。扩大VQMIVC干净对照只有13比160通过完整门槛。另一个24配对参考裁剪实验提高身份正确数，但完整合格仍只有1比24。基础质量限制了防护分母，所以我们不报告缺乏有效分母的跨模型成功率。','docs/21_论文质量续研.md；docs/evidence/2026-11-18-vqmivc-reference-trim/');
table(s,[['干净对照','结果','解释'],['扩大队列','完整通过 13/160','有效分母仍偏少'],['固定参考裁剪','身份 11/24 到 14/24','部分身份改善'],['同一裁剪对照','完整通过仍 1/24','完整质量覆盖未扩大']],{y:195,height:285,widths:[350,380,418],fontSize:25});
text(s,'这些计数描述干净转换覆盖率，不能当作防护成功率。',66,560,1148,70,29,colors.red);

s=slide('HTTPS 公网系统验收','教师现在可以直接通过HTTPS访问，不需要SSH隧道。Caddy和FastAPI在华为云运行，证书由受信任CA签发并配置自动续期。公网真实快速请求约24秒，五份音频和报告均可下载。Edge完成实际上传和播放，没有混合内容请求。在线仍只提供VG和谱投影，不能冒充离线混合候选的结果。','docs/evidence/2026-11-28-https/api-verification.json；browser-verification.json；tls-verification.json');
image(s,'docs/evidence/2026-11-28-https/results.png',66,145,735,440);
text(s,'Tesla T4\nFastAPI 和 Caddy\n受信任 TLS 1.3\n5 个 WAV 和报告',837,169,375,220,29,colors.accent,true);
text(s,'快速 API 验证 24.77 秒\n证书自动续期已配置',837,445,375,108,24);
text(s,'https://121.36.97.231',66,608,1148,46,29,colors.accent,true);

s=slide('扩展证据对应课程要求','扩展部分从场景问题开始，用同句配对控制验证，再用裁剪和掩蔽等诊断解释原因，最后冻结改进方案做独立验证。这四层都有实际记录，但小样本收益和未完成的真实平台测试限制了结论。加分由教师判断，HTTPS本身属于基本部署证据。','docs/13_课程要求与交付清单.md；docs/30_最终课程报告.md §10');
table(s,[['扩展层级','本组可核验证据'],['场景问题','编码、重采样、轻声裁剪与质量冲突'],['控制量化','配对干净控制、固定新句、消融'],['原因分析','裁剪波形、掩蔽超额、代理迁移偏差'],['改进验证','唯一候选的独立配对与人物聚类区间']],{height:355,widths:[350,798],fontSize:26});
text(s,'未实测社交平台链路，未开展真人 MOS。',66,578,1148,55,27,colors.muted);

s=slide('结论与分工','我们交付了可运行复现、可复核配对实验和公网系统。固定混合的完整独立点估计为15比23，尚不足以确认稳定增益。主要限制是已注册人物、小样本、替代资源和第二转换器基础质量。石锐杰负责部署接入并参与复现验证，张书瑞负责论文理解并参与复现分析。组号分配和资源分享按实际状态补齐。','docs/30_最终课程报告.md §10-12；docs/evidence/2026-11-28-submission/facts.json');
text(s,'完整独立结果 15/23，配对基线 14/23',66,162,1148,64,36,colors.accent,true);
text(s,'小样本点估计改善，人物聚类区间跨零\n尚未完成论文同规模同权重精确复现',66,274,1148,114,30);
text(s,'石锐杰 2665（组长）  部署接入，参与复现与验证\n张书瑞 1984             论文理解，参与复现与分析',66,463,1148,105,27);
text(s,'组号尚未分配。在线访问与全部结果边界见最终报告。',66,612,1148,42,24,colors.muted);

await fs.writeFile(path.join(root,'docs/31_最终9分钟讲稿.md'),`# Voice Guard 最终九分钟汇报讲稿\n\n总计 540 秒，共 14 页。建议张书瑞讲第 1-7 页，共 245 秒；石锐杰讲第 8-14 页，共 295 秒。此为演练分配，需两人按本人工作练习。组号尚未分配。\n\n${notes.join('\n')}`,'utf8');
const candidatePath=path.join(stage,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(candidatePath);
for(const [index,sl] of p.slides.items.entries()){
  const png=await p.export({slide:sl,format:'png',scale:1});
  await fs.writeFile(path.join(stage,`slide-${String(index+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
const result=await finalizePresentation({workspaceDir:root,candidatePath,finalPath:final,
  pythonExecutable:process.env.RUNTIME_PYTHON,
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...nativeTables.flatMap(n=>['--require-native-table-slide',String(n)])],
  explicitTotalSlideCount:14,requiredNativeTableOwnerSlides:nativeTables,requiredNativeChartOwnerSlides:[],
  fontPolicy:{basis:'reference',families:[font],referencePath:path.join(root,'deliverables/Voice_Guard_9分钟汇报.pptx'),referenceSha256:'d32b0acfc3f19d72c028409019a1f16d6c8dba46748eece7eed586602bc74344'},
  verifyArtifactToolImport:true,receiptPath:path.join(stage,`${path.basename(final)}.validation.json`)});
console.log(JSON.stringify(result,null,2));
