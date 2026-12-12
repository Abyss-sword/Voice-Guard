# A036 · Voice Guard 语音隐私保护

[在线体验](https://121.36.97.231/#/methods/group_a036_voice_guard) · [下载 WPS 答辩 PPT（内嵌音频）](https://raw.githubusercontent.com/Abyss-sword/Voice-Guard/codex/huawei-ecs-reproduction/deliverables/A036-Voice-Guard-WPS.pptx) · [实验报告](deliverables/石锐杰2665_张书瑞1984_Voice%20Guard.pdf) · [模型下载（120 MB）](https://121.36.97.231/downloads/VoiceGuard-A036.zip) · [课程前端](https://github.com/Abyss-sword/algorithm_research_frontend/tree/group_a036_submission)

我们复现了 [Voice Guard（IJCAI 2023）](https://www.ijcai.org/proceedings/2023/535)，在发布录音前加入扰动，使语音转换模型更难模仿说话人的声音。石锐杰（2665，组长）负责部署、接入和实验验证，张书瑞（1984）负责论文分析和实验设计，两人共同实现算法。

## 先听一次

打开在线页面，点「用样例试一试」，选择「原始 VG」，勾选「快速模式」，点「开始处理」。先听原音和保护版，再对比用它们合成的两段新语音。还可以下载单独的扰动和 JSON 报告。自带录音限 0.25 至 8 秒、单文件 30 MiB 以内。

## 在本机运行

Python 3.10 或 3.11。以下为 CPU 版，首次启动自动下载并核验模型、声纹注册库和参考录音，无需训练。已有压缩包可在启动命令后加 `--bundle 文件路径`。

```bash
git clone --branch codex/huawei-ecs-reproduction --single-branch https://github.com/Abyss-sword/Voice-Guard.git
cd Voice-Guard
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r deploy/requirements.txt
python scripts/demo.py
```

Windows PowerShell 将激活命令换成 `.\.venv\Scripts\Activate.ps1`。华为云 T4 使用 Ubuntu 22.04，将安装地址末尾的 `cpu` 改为 `cu124`，再运行 `python scripts/demo.py --device cuda`。

在另一终端进入项目目录并激活环境，运行下面的命令。脚本提交一条真实录音并检查 5 个 WAV 和 1 份 JSON，结果写入 `outputs/demo-check/`。

```bash
python tools/verify_platform_api.py --audio platform/samples/group_a036_voice_guard/input.wav --method vg --native-upload --out outputs/demo-check
```

## 实验结果与复核

我们先用谱投影控制噪声，再用合成音的声纹反馈细化扰动。试合成后，只有模仿更难且保护音仍匹配本人时，才替换原方案。[试听同一句话的三次合成](deliverables/audio/p228-三段合成音.wav)：未保护、快速谱投影、加入反馈。

| 离线配对实验 | 快速谱投影 | 加入合成反馈与筛选 |
|---|---:|---:|
| 200 条录音，800 组转换（含 40 条开发录音） | 132/213（62.0%） | **157/213（73.7%）** |
| 同一批说话人另测 40 条录音，160 组转换 | 25/40（62.5%） | **30/40（75.0%）** |

分母只计未保护时声纹、音质和转写都合格的转换。成功要求保护音仍合格，模仿至少一项失格。200 条回测中，197 条保留本人声纹，平均词错误率为 1.66%。网页可体验原始 VG 和谱投影；反馈筛选在华为云离线运行。

在仓库根目录运行 `python tools/spectrum_report.py docs/evidence/spectrum-trial`，无需 GPU 或权重。`feedback-replay` 对应原 800 组回测，`feedback-confirm` 对应新录音。

[实验分析与逐组结果](docs/37_稀疏谱投影与试合成筛选.md) · [答辩材料](deliverables/) · [模型与数据来源](docs/32_资源索引与恢复.md) · [接口说明](platform/README-group.md) · [部署说明](deploy/README.md)
