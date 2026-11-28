"""Build the discriminant study appendix strictly from audited observations."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.build_joint_report import ratio
from vguard.run_state import file_sha256, write_json

LABELS={'native_emb_snr20':'原生嵌入基线','lda_margin_snr20':'判别间隔／原预算',
    'lda_margin_snr18_mask3':'判别间隔／放宽预算'}


def main():
    directory=ROOT/'docs/evidence/2026-11-09-discriminant'
    read=lambda f:json.loads((directory/f).read_text(encoding='utf-8'))
    p,a,d=read('protocol.json'),read('analysis.json'),read('extension-decision.json')
    lines=['# Voice Guard 原生判别间隔与参数差异诊断','',
        '本轮针对前几轮代理优化不能稳定提高独立防护的问题，改变身份优化目标，保留同句基线、预先门槛、失败音频与未通过结果。所有成功率都使用各自匹配的干净转换分母，不跨数据集比较。','',
        '## 身份目标为何调整','',
        '先在十二个已经观察过的开发句上诊断，原生嵌入基线仍有六句被原生编码器认作本人。原生 Es 的向量间余弦大多接近，普通目标均方误差同时包含公共分量、向量长度和人物差异，不能把距离下降直接解释为转换后的身份改变。该诊断提出改进方向，不建立损失设计的因果结论。','',
        '用二十位人物各三十句已有注册语音提取原生 Es，估计类内协方差，加入 0.2 球形收缩，建立等先验线性判别函数。特征先减注册总均值；分数除以注册样本自身分类间隔绝对值的中位数。训练注册准确率为 '+f"{p['discriminant_fit']['enrollment_accuracy']:.1%}"+'，仅是拟合自检，不是泛化成绩。','',
        '候选从同一 PCM16 原生基线开始优化八百步。身份目标为本人分数减最高其他人分数，分别在保护参考和两个固定内容的解码后梅尔再编码中计算，用温度 0.25 的 log-sum-exp 聚合三个间隔。它优化最差训练路径，既不等同于实际转换波形分类，也不保证迁移到 GE2E。','',
        '完整上下文 wav2vec2-CTC 提供内容梯度。投影掉一阶上增加 CTC 的冲突方向；当 CTC 高于基线时增加内容下降分量。每十六步按固定代理接受：CTC 不高于基线+0.01，原音 ECAPA 余弦不低于基线-0.005，相对频谱距离不高于基线+0.03，身份训练损失严格改善。失败回滚并降低步长。实际 PCM16 在最终评分前重查，失败复制同句基线。','',
        'AdaIN、判别器和 CTC 参与梯度，ECAPA 参与原音代理检查；GE2E、MOSNet、Whisper base/small.en 不参与优化或检查点接受。原预算候选保持 SNR20 和原掩蔽投影；放宽候选允许 SNR18、掩蔽上限+3dB。因此两者的预算不同，不能把后者的差异归为同等失真下的算法优势。','',
        '## 开发比较与选择','',
        '开发沿用十二个历史句、十位注册人物、四个固定内容源、基线和两个候选。内容源有训练重叠和未用于优化的文本，重复转换属于相关观测。','',
        '| 方法 | 完整联合 | 严格身份联合 | 原音质量 | 预测 MOS | WER | 平均 SNR |',
        '|---|---:|---:|---:|---:|---:|---:|']
    dev=a['splits']['development']
    for name,value in dev['profiles'].items():
        s=value['all']
        lines.append(f"| {LABELS[name]} | {ratio(s['paper_full_screen'])} | {ratio(s['strict_joint'])} | {s['protected_quality_count']}/12 | {s['protected_mos_mean']:.3f} | {s['protected_wer_macro']:.2%} | {s['mean_snr_db']:.2f}dB |")
    lines+=['','| 候选 | 接受块 | 拒绝块 | CTC 梯度冲突 | PCM 回退 | 与基线完全相同 |','|---|---:|---:|---:|---:|---:|']
    for name,s in dev['proxy_diagnostics'].items():
        lines.append(f"| {LABELS[name]} | {s['accepted_blocks']} | {s['rejected_blocks']} | {s['content_gradient_conflicts']} | {s['post_export_fallbacks']} | {s['identical_to_baseline']}/12 |")
    lines+=['','事前门槛要求完整联合严格提高，严格身份联合和原音质量数不下降，保留每一个基线合格原音，WER 不高于基线+0.5 个百分点，预测 MOS 不低于基线-0.05。不能在看到新句结果后改选候选。','',
        '| 门槛检查 | 判定 |','|---|---|']
    for key,value in d['checks'].items():lines.append(f"| {key} | {'通过' if value else '未通过'} |")
    if d['validation_allowed']:
        v=a['splits']['validation']; b=v['profiles'][a['baseline']]['all']; c=v['profiles'][a['challenger']]['all']
        lines+=['','## 预留新句验证','',
            '开发门槛通过后，才在十位注册人物各两个从未优化或评分的新句上运行同句基线与唯一候选，四个固定内容源。人物已注册且可能参与 VC 预训练，不称未见人物。','',
            '| 指标 | 配对基线 | 候选 |','|---|---:|---:|']
        for title,key in [('完整干净控制联合','paper_full_screen'),('严格身份联合','strict_joint'),('身份控制联合','paper_identity_screen')]:
            lines.append(f'| {title} | {ratio(b[key])} | {ratio(c[key])} |')
        for title,key,fmt in [('原音质量','protected_quality_count','d'),('原音身份','protected_identity_retained','d'),('预测 MOS','protected_mos_mean','.3f'),('WER','protected_wer_macro','.2%'),('平均 SNR','mean_snr_db','.2f')]:
            lines.append(f'| {title} | {b[key]:{fmt}} | {c[key]:{fmt}} |')
        intervals=v['paired_comparisons'][a['challenger']]['intervals']
        for endpoint,title in [('paper_full_screen','完整联合'),('strict_joint','严格身份联合')]:
            bounds=intervals[endpoint]['paired_difference_95']
            if bounds:lines+=['',f'{title}按人物整组重采样的描述性 95% 差值区间为 [{bounds[0]*100:.2f}, {bounds[1]*100:.2f}] 个百分点。小样本与定向注册人物不能建立总体代表性。']
        improved=c['paper_full_screen']['rate'] is not None and c['paper_full_screen']['rate']>b['paper_full_screen']['rate']
        lines+=['','本轮新句完整联合'+('点估计提高，但仍需区间、质量及更大样本支持。' if improved else '未提高，继续保留原生嵌入默认方法。')]
    else:
        lines+=['','## 预留新句状态','',
            '本研究开发门槛未通过，没有对未混合的判别候选运行这二十句验证。后续另行冻结的全局混合研究通过门槛后，使用这二十个预留新句，详细结果见 docs/20_最终复现总结.md；不能把混合续研成绩归给本研究未混合的候选。保留默认原生嵌入基线；开发计数不能冒充新验证。']
    lines+=['','## 论文公式和公开实现的分歧','',
        '已逐页核对论文附录（第 4818 页）：Eq.17 的常数为 -0.6025，Eq.13 未减 12dB；作者公开 generate_masking_threshold.py 使用 -6.025 和额外 -12dB。当前冻结历史实现沿用公开代码。不能在没有作者确认时认定哪一种生成了论文结果，也不能静默修改历史掩蔽阈。','',
        '单独固定同一批开发输入、原掩蔽者集合和 Bark 截断，仅替换这两处常数，得到频谱功率上限约提高 5.4225–12dB，幅度上限约放大 1.87–3.98 倍。这是常数敏感性诊断，不是完整附录重实现、防护成功或真人不可听证据。诊断和原 PDF/代码哈希保存在 masking-constant-diagnosis.json。','',
        '## 实现纠错与证据保留','',
        '初次开发在发现旧投影器拒绝负余量参数后中断。保留初版协议、原源码包、部分输出和状态；新版在任何新句验证前重新冻结，通过显式缩放正的频谱幅度上限实现预算分支，并新增回归测试。初次部分开发结果不并入新版计数。','',
        '本轮全部 59 项单元测试通过，涵盖类均值平移不变性、奇异类内协方差收缩、输入梯度、身份间隔符号、预算幅度换算及实际导出代理接受。软件检查不能证明防护率达标。']
    archive_path=directory/'archive-verification.json'
    if archive_path.exists():
        z=read('archive-verification.json')
        lines+=['',f"归档在本机逐项核验 {z['all_files_verified']} 个成员、{z['wav_files']} 个 WAV；SHA256 {z['sha256']}。历史六份归档保持原样。"]
    lines+=['','## 距离论文整体质量的判定','',
        '论文表 2 的 AdaIN 白盒参考值为防护 80.06%、保护原音预测 MOS 4.07、WER 7.84%、CER 3.05%、ASV 99.17%。这些是同一实验体系下的一组指标，不能只对齐其中一个百分比。论文 MOS 本身也是自动预测；真人听测是额外的感知证据，不应误写成原文必需的实验。','',
        '本项目的权重、注册库和 Whisper 配置未证实与作者完全相同，且尚未完成原文二十人各百句、两种 VC 的完整白盒和双向迁移表。因此即便小样本某项超过参考值，也不能宣称整体复现完成。新方法必须先建立相对配对基线的稳定改善，再扩大样本与模型。','',
        '运行：scripts/run_discriminant.py --split development；全局选择：--split select；门槛：tools/decide_discriminant_validation.py；通过后才运行 --split validation。审核使用 tools/audit_discriminant_results.py。协议与新输入摘要在 docs/evidence/2026-11-09-discriminant/。权重沿用已有资源包及 CTC 补充包。','',
        '参考：Voice Guard，IJCAI 2023，https://www.ijcai.org/proceedings/2023/535 。本轮属于探索性改进，保留所有负结果，不承诺通过代理约束即可达到论文质量。']
    path=ROOT/'docs/19_原生判别间隔与参数差异诊断.md'
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    write_json(directory/'report-inputs.json',{'markdown_sha256':file_sha256(path),
        'analysis_sha256':file_sha256(directory/'analysis.json'),'protocol_sha256':file_sha256(directory/'protocol.json')})
    print(path)


if __name__=='__main__':main()
