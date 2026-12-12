# A036 课程材料

- [实验报告](石锐杰2665_张书瑞1984_Voice%20Guard.pdf) · [LaTeX 源码和插图](latex/)。在 `latex` 目录运行两次 `xelatex report.tex` 即可生成七页双栏论文。
- [下载 WPS 答辩 PPT](https://raw.githubusercontent.com/Abyss-sword/Voice-Guard/codex/huawei-ecs-reproduction/deliverables/A036-Voice-Guard-WPS.pptx) · [普通版 PPT](A036-Voice-Guard.pptx) · [石锐杰单人讲稿](石锐杰_线上答辩讲稿.md) · [离线放映](现场试听版/石锐杰_线上答辩.html)。主讲 15 页，约 8 分 34 秒，第 16 页供答疑。WPS 放映时点击第 2、3、4、7、8、11 页「连续播放」左侧的橙色喇叭。
- [三段合成音](audio/p228-三段合成音.wav) · [完整六段录音](audio/p228-完整六段.wav) · [评分与来源](audio/listening.json)。完整录音先放三段参考音，再放对应合成音，每组均按未保护、快速谱投影、加入反馈的顺序播放。样例为 VCTK p228_106 × p226_004（CC BY 4.0）。
- [评分与复核代码](VoiceGuard-20261212-扩样复核.zip) · [合成反馈实验](../docs/37_稀疏谱投影与试合成筛选.md) · [快速谱投影基线](../docs/35_扩样验证.md)

解压复核包，进入包含 `tools` 的目录运行 `python tools/spectrum_report.py docs/evidence/spectrum-trial`。无需 GPU 和权重。`feedback-replay` 为原 800 组回测（132/213 → 157/213），`feedback-confirm` 为另外 40 条新录音（25/40 → 30/40）。`python tools/summarize_expanded.py combined` 单独复核早期基线。

在算法仓库根目录运行 `python tools/plot_course_paper.py` 可重绘图 2、3、5、6、7。脚本读取[超限量矩阵](../docs/evidence/2026-11-04/quality/p225_040_excess.npz)、[逐句对照](../docs/evidence/2026-11-09/cloud/course/2026-11-09/)、[基线](../docs/evidence/2026-12-12-expanded/)和[反馈评分](../docs/evidence/spectrum-trial/)。编译论文无需重绘。
