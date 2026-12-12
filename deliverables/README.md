# A036 课程材料

- [实验报告](石锐杰2665_张书瑞1984_Voice%20Guard.pdf)（[LaTeX 源码](latex/report.tex)，在 `latex` 内运行两次 `xelatex report.tex`）
- [9 分钟汇报](A036-Voice-Guard.pptx) · [双人讲稿](双人讲稿.md) · [四段试听](四段试听.wav)
- [800 组评分与复核代码](VoiceGuard-20261212-扩样复核.zip) · [实验设计和分组结果](../docs/35_扩样验证.md)

在空目录解压复核包，进入含 `tools` 的目录，运行 `python tools/summarize_expanded.py combined`。无需 GPU 和模型。输出应包含 200 条录音、800 组转换和完整防护 132/213。
