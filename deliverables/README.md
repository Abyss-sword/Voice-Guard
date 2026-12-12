# A036 课程材料

- [实验报告](石锐杰2665_张书瑞1984_Voice%20Guard.pdf) · [LaTeX 源码和插图](latex/)。进入 `latex` 目录运行两次 `xelatex report.tex` 即可生成六页双栏论文。
- [下载 WPS 答辩 PPT](https://raw.githubusercontent.com/Abyss-sword/Voice-Guard/codex/huawei-ecs-reproduction/deliverables/A036-Voice-Guard-WPS.pptx) · [石锐杰单人讲稿与答辩备忘](石锐杰_线上答辩讲稿.md) · [原版 PPT](A036-Voice-Guard.pptx)。预计 8 分 35 秒。WPS 放映时，点击第 2、3、4、7、8、10 页「连续播放」左侧的橙色喇叭即可试听整组录音。
- [800 组评分与复核代码](VoiceGuard-20261212-扩样复核.zip) · [实验设计和分组结果](../docs/35_扩样验证.md)

在空目录解压复核包，进入含 `tools` 的目录，运行 `python tools/summarize_expanded.py combined`。无需 GPU 和模型。输出应包含 200 条录音、800 组转换和完整防护 132/213。

从算法仓库根目录运行 `python tools/plot_course_paper.py` 可重绘图 2、3、5、6。脚本读取[超限量矩阵](../docs/evidence/2026-11-04/quality/p225_040_excess.npz)、[逐句对照](../docs/evidence/2026-11-09/cloud/course/2026-11-09/)与[扩样评分](../docs/evidence/2026-12-12-expanded/)，无需推理。直接编译论文时无需重绘。
