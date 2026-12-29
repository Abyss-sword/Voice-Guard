# A036 · Voice Guard 语音隐私保护

[在线体验](https://miruikediyikeai.github.io/voice-guard-a036/) · [下载 WPS 答辩 PPT（内嵌音频）](https://raw.githubusercontent.com/Abyss-sword/Voice-Guard/codex/huawei-ecs-reproduction/deliverables/A036-Voice-Guard-WPS.pptx) · [实验报告](deliverables/双人答辩定稿/石锐杰2665_张书瑞1984_Voice%20Guard.pdf) · [模型权重](#模型权重) · [课程前端](https://github.com/Abyss-sword/algorithm_research_frontend/tree/group_a036_submission)

我们复现了 [Voice Guard（IJCAI 2023）](https://www.ijcai.org/proceedings/2023/535)，在发布录音前加入扰动，使语音转换模型更难模仿说话人的声音。石锐杰（2665，组长）负责华为云部署、实验设计与验证，张书瑞（1984）负责论文分析和前端接入，两人共同实现算法。

## 先听一次

GitHub Pages 托管网页和样例，华为云关机时仍可试听。实时处理和模型直链需要云主机在线。首页样例来自同一次网页实跑。p234 的录音在保护前后都匹配本人；用它模仿同一句话，后半句的音高明显降低，与本人的声纹相似度从 0.579 降到 0.065。

试跑时选「模仿结果 · p234」，点「用样例试一试」载入原音和参考句，保留默认的「自适应谱投影 + 合成反馈」和快速模式，点「开始处理」。自带录音请留空说话人编号，页面用本次原音作声纹参考。可下载五段音频和 JSON 报告。自带录音限 0.25 至 8 秒、单文件 30 MiB 以内。

## 模型权重

从[百度网盘](https://pan.baidu.com/s/1LGt1YAlMahOmymow0jpfCw?pwd=9ibs)下载 `VoiceGuard-A036.zip`（约 120 MB），提取码 `9ibs`。克隆仓库后把压缩包放在 `Voice-Guard/` 下，与 `scripts/` 同级。启动时会自动解压。

## 在本机运行

下面是 Linux CPU 环境的启动步骤，使用 Python 3.10 或 3.11。要同时启动网页，可直接按[前端仓库的本机运行说明](https://github.com/Abyss-sword/algorithm_research_frontend/tree/group_a036_submission#本机运行)操作。

```bash
git clone --branch codex/huawei-ecs-reproduction --single-branch https://github.com/Abyss-sword/Voice-Guard.git
cd Voice-Guard
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r deploy/requirements.txt
python scripts/demo.py --bundle VoiceGuard-A036.zip
```

Windows PowerShell 将激活命令换成 `.\.venv\Scripts\Activate.ps1`。华为云 T4 使用 Ubuntu 22.04，将安装地址末尾的 `cpu` 改为 `cu124`，再运行 `python scripts/demo.py --device cuda --bundle VoiceGuard-A036.zip`。

在另一终端进入项目目录并激活环境，运行下面的命令。脚本提交一条真实录音并检查 5 个 WAV 和 1 份 JSON，结果写入 `outputs/demo-check/`。

```bash
python tools/verify_platform_api.py --audio platform/samples/group_a036_voice_guard/input.wav --method vg-adaptive --native-upload --out outputs/demo-check
```

## 核心代码

从 [`Pipeline.protect`](vguard/pipeline.py) 看完整流程：读取录音、生成保护音，再用同一句话分别合成两段模仿音。

- [原论文两阶段优化](vguard/attack.py)：先干扰声纹，再用听觉掩蔽约束扰动。
- [谱投影](vguard/masking.py)与[迭代优化](vguard/staged_recovery.py)：限制各时频位置的扰动幅度。
- [合成反馈](vguard/feedback.py)与[自适应决策](vguard/online.py)：用试合成结果判断是否需要继续优化，以及是否保留新候选。

## 五组对照实验

20 名说话人各提供 2 条新录音，每条模仿 4 句。160 组中有 46 组在未保护时就能模仿成功。发布音的声纹、音质和转写都合格，且模仿音至少一项不合格，才算防护成功。

| 方法 | 完整防护 | 发布音合格 | 发布音预测 MOS | 发布音平均词错误率 |
| --- | ---: | ---: | ---: | ---: |
| VG 快速步数 | 4/46（8.7%） | 3/40 | 2.879 | 24.91% |
| VG 完整步数 | 6/46（13.0%） | 4/40 | 2.931 | 28.87% |
| 快速谱投影 | 30/46（65.2%） | 36/40 | 4.051 | 1.67% |
| 加入合成反馈 | 35/46（76.1%） | 36/40 | 4.038 | 1.67% |
| 自适应谱投影与合成反馈 | 38/46（82.6%） | 36/40 | 4.024 | 1.67% |

将 VG 从 300 步、第二阶段每轮 200 步提高到 3,000 步、每轮 1,500 步，平均每条优化耗时从 32.4 秒升至 186.3 秒。新增的两组成功来自同一条录音。后三组有同样的 36 条发布音达标，合成反馈和自适应预算合计净增 8 组防护成功。

网页提供四种方法。选择「原始 VG」，通过快速模式开关切换两种步数。网页用 ECAPA 比较单次声纹，表中结果使用 GE2E、MOSNet 和 Whisper 离线评分。

用 Python 标准库从逐条记录复算五组结果。

```bash
python tools/paired_full_report.py --read docs/evidence/2026-12-13-blind/vg-full.json
```

[实验设计与分析](docs/40_VG完整步数对照.md) · [完整步数数据](docs/evidence/2026-12-13-blind/vg-full.json) · [答辩材料](deliverables/) · [模型与数据来源](docs/32_资源索引与恢复.md) · [接口说明](platform/README-group.md) · [云端部署](https://github.com/Abyss-sword/algorithm_research_frontend/blob/group_a036_submission/docs/A036-cloud.md)

开发过程日志（docs/01–22）保留在 master；课程版快照仍在 `codex/huawei-ecs-reproduction` 分支。
