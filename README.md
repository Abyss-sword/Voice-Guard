# Voice Guard 语音隐私主动防御

语音识别与合成课程大作业，选题 A036。按已确认的非开源选题范围进行单篇抽样复现。

[教师在线演示](https://121.36.97.231/#/methods/group_xx_voice_guard) · [最终报告正文](docs/30_最终课程报告.md) · [最终材料目录](deliverables/final-2026-11-28/) · [九分钟讲稿](docs/31_最终9分钟讲稿.md)

| 成员 | 学号后四位 | 角色与贡献 |
| --- | --- | --- |
| 石锐杰 | 2665 | 组长，负责华为云部署与系统接入，参与算法复现和实验验证 |
| 张书瑞 | 1984 | 组员，负责论文阅读与方法理解，参与算法复现和实验分析 |

组号尚未分配，保留联调 ID `group_xx_voice_guard`。权重云盘分享链接尚未生成，上传包已准备，见[资源索引](docs/32_资源索引与恢复.md)。正式课程 PR 待组号分配，正文已备好，见[PR 草稿](docs/33_课程PR提交草稿.md)。

## 实现与结论

论文为 Li 等的 [Voice Guard，IJCAI 2023](https://www.ijcai.org/proceedings/2023/535)。本项目实现可微语音特征、时域扰动、心理声学掩蔽和两阶段优化；接入官方 AdaIN-VC、独立身份与质量评估、FastAPI 和课程前端。作者代码、第三方权重及数据按各自来源条款使用。

| 完整独立验证 | 同句原生基线 | 固定 50% 混合候选 |
| --- | --- | --- |
| 完整干净控制下联合 | 14/23（60.9%） | 15/23（65.2%） |
| 严格身份联合 | 44/69（63.8%） | 46/69（66.7%） |
| 保护原音质量合格 | 18/20 | 18/20 |
| 保护原音预测 MOS | 3.926 | 3.906 |
| small.en WER | 0.42% | 0.42% |

两法共享 20 条预留参考和四个内容源。按人物聚类的两个 95% 差值区间均跨零，尚未建立稳定收益，保留原生基线默认。开发结果、旧评分器结果及不同队列分别报告。论文同规模同权重成绩尚未复现，MOSNet 不等于真人 MOS，项目谱距离不与论文 MCD 直接对照。

后续清理与转换代理多数未过筛选。VQMIVC 扩大干净对照仅 13/160 完整合格，最近参考裁剪完整合格仍 1/24，不能据此声称可靠跨模型防护。完整结论、负结果和证据见[最终报告](docs/30_最终课程报告.md)。历史材料保留于 `docs/04_报告.md`、`docs/14_论文质量追赶.md` 至 `docs/27_输出波形分差.md` 及 `docs/evidence/`。

## 在线验收

教师打开 [HTTPS 方法页面](https://121.36.97.231/#/methods/group_xx_voice_guard)，上传 0.25–8 秒单人语音，选择原始 VG、开启快速模式并开始处理。使用“用样例试一试”后也可调整这两个选项。返回五份音频及 JSON，支持播放和下载。

2026-11-28 已实测公网 TLS 1.3、证书信任、HTTP 自动跳转、真实 GPU 请求、五音频播放和结果下载。[HTTPS 证据](docs/evidence/2026-11-28-https/README.md)与[部署维护](docs/28_公网访问部署.md)记录了边界。Caddy 和后端开机自启，实例需保持开机。IP 证书自动续期已配置，尚未跨周期观察。

在线提供 `vg` 和 `vg-projected`，离线候选 `lda_blend50` 未作为在线选项。在线只做 ECAPA 闭集身份检查，不计算 MOS/WER。快速样例的干净转换可能不通过筛选，页面如实显示；接口处理成功不等同防护有效。

## 环境与资源

建议 Ubuntu 22.04、Python 3.10–3.12、PyTorch/torchaudio 2.5.1。正式 GPU 环境用 CUDA 12.4，CPU 用于开发和联调。先安装相应 CPU/CUDA wheel，再安装固定依赖：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r deploy/requirements.txt
python scripts/reproduce.py models
python scripts/reproduce.py data-subset --max-hours 2
python scripts/reproduce.py registry --device cuda
```

Windows 使用 `.venv/Scripts/Activate.ps1`。CPU 环境改用 PyTorch CPU 索引，并在启动时传 `--device cpu`。独立评估另安装 `deploy/quality-recovery-requirements.txt` 及 `deploy/evaluation-requirements.txt`，恢复对应补充模型，见[资源索引](docs/32_资源索引与恢复.md)。

## 启动与检查

```bash
python platform/service/adapter.py --model-dir checkpoints/adain-vc-official --registry outputs/registry.npz --attack-registry outputs/registry_vc.npz --vctk data/VCTK22 --device cuda
curl http://127.0.0.1:8020/health
python -m unittest discover -s tests
node tools/check_platform.mjs ../algorithm_research_frontend
```

前端位于同级 `algorithm_research_frontend`，运行其 `npm test`、`npm run build`、`npm run dev`。方法配置默认使用已部署 HTTPS 服务，具体协议见[平台接入](docs/10_课程平台接入说明.md)。需要本机后端时同时修改两份镜像方法 JSON 的 endpoint，再运行契约检查。

## 实验与复核

原实验入口 `scripts/reproduce.py`，固定混合研究为 `scripts/run_discriminant_blend.py`，审核为 `tools/audit_blend_results.py`。协议、输入、代码和导出音频均有摘要。精确重放历史研究需要对应归档中的执行源码与资源；更换代码或数据应新建协议和输出目录，不能改写原冻结记录。

- [固定混合独立验证](docs/evidence/2026-11-09-discriminant-blend/README.md)
- [后续质量续研](docs/21_论文质量续研.md)与[轨迹验证](docs/22_低扰动轨迹验证.md)
- [VQMIVC 参考裁剪](docs/evidence/2026-11-18-vqmivc-reference-trim/README.md)
- [加分项证据与验收自查](docs/08_验收自查.md)
- [成员及提交信息](deliverables/提交信息模板.md)

## 交付材料

最终材料集中在 `deliverables/final-2026-11-28/`，含 PDF、LaTeX 源码、插图、BibTeX 和 14 页可编辑 PPT。讲稿总计 540 秒，两人均需按实际工作演练。旧报告与旧 PPT 保留用于历史比较，以最终材料为验收主线。

模型合集位于本机 `outputs/submission/upload/VoiceGuard-resources-20261128.zip`，1,460,251,167 字节，SHA-256 为 `56382880f155e40dbb76661eb992c31fd050f6c46aa0278224b6553176ece430`。用户尚未上传云盘，不能把本机路径当成教师可下载链接。原始数据、模型、运行环境、用户任务与 SSH 私钥不进入源码提交。
