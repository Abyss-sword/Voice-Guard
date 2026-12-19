# A036 · Voice Guard 语音隐私保护

[在线体验](https://miruikediyikeai.github.io/voice-guard-a036/) · [下载 WPS 答辩 PPT（内嵌音频）](https://raw.githubusercontent.com/Abyss-sword/Voice-Guard/codex/huawei-ecs-reproduction/deliverables/A036-Voice-Guard-WPS.pptx) · [实验报告](deliverables/石锐杰2665_张书瑞1984_Voice%20Guard.pdf) · [百度网盘模型权重（120 MB）](https://pan.baidu.com/s/1LGt1YAlMahOmymow0jpfCw?pwd=9ibs) · [课程前端](https://github.com/Abyss-sword/algorithm_research_frontend/tree/group_a036_submission)

我们复现了 [Voice Guard（IJCAI 2023）](https://www.ijcai.org/proceedings/2023/535)，在发布录音前加入扰动，使语音转换模型更难模仿说话人的声音。石锐杰（2665，组长）负责华为云部署、实验设计与验证，张书瑞（1984）负责论文分析和前端接入，两人共同实现算法。

## 先听一次

GitHub Pages 托管网页和样例，华为云关机时仍可试听。实时处理和模型直链需要云主机在线。页面的「本人录音」和「模仿结果」来自同一次自适应实验。p245 本人录音在保护前后都匹配本人，用它模仿同一句话时，匹配从 p245 变为 p246。

试跑时选「本人录音 · p245」，点「用样例试一试」，保留默认的「自适应谱投影 + 合成反馈」和快速模式，点「开始处理」。自带录音请留空说话人编号，页面用本次原音作声纹参考。可下载五段音频和 JSON 报告。自带录音限 0.25 至 8 秒、单文件 30 MiB 以内。

## 模型权重

[百度网盘下载](https://pan.baidu.com/s/1LGt1YAlMahOmymow0jpfCw?pwd=9ibs)，提取码：9ibs。文件名：VoiceGuard-A036.zip；SHA-256：b3ba15f216ee5cfe07811e984ba1281db923c643c13194a93a307eade451e47a。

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
python tools/verify_platform_api.py --audio platform/samples/group_a036_voice_guard/input.wav --method vg-adaptive --native-upload --out outputs/demo-check
```

## 实验结果与复核

我们先用谱投影控制噪声，再用合成音的声纹反馈细化扰动。试合成后，只有模仿更难且保护音仍匹配本人时，才替换原方案。[试听同一句话的三次合成](deliverables/audio/p228-三段合成音.wav)：未保护、快速谱投影、加入反馈。

固定参数后，从同一批 20 位说话人中各另抽 2 条录音。160 组未保护转换中，46 组同时通过声纹、音质和转写检查。VG 快速复现、快速谱投影、加入合成反馈、再调扰动预算分别防住 4、30、35、38 组（最终 82.6%）。自适应调整比固定预算多防住 3 组，36/40 条发布音合格。此前 200 条回测为 184/213（86.4%），含 40 条开发录音。

VG 为本组快速复现，四组使用相同录音和评分，计算量不同。网页支持四种方案，显示真实处理阶段、候选取舍和信噪比。网页相似度由 ECAPA 计算，完整防护率来自独立的离线实验。

运行 `python tools/paired_report.py` 复核新录音四组对照，运行 `python tools/adaptive_report.py docs/evidence/2026-12-13-adaptive2` 复核回测和上轮复测。只需 Python 标准库。

[实验分析与逐组结果](docs/39_新录音四组对照.md) · [答辩材料](deliverables/) · [模型与数据来源](docs/32_资源索引与恢复.md) · [接口说明](platform/README-group.md) · [部署说明](deploy/README.md)
