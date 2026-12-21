# A036 · Voice Guard 课程材料

[实验报告](双人答辩定稿/石锐杰2665_张书瑞1984_Voice%20Guard.pdf) · [LaTeX 源码](latex/) · [五组结果与分析](../docs/40_VG完整步数对照.md)

| 材料 | 内容 |
| --- | --- |
| [主讲 PPT](A036-Voice-Guard-WPS.pptx) · [双人讲稿](石锐杰_线上答辩讲稿.md) | 18 页。第 14 页比较 p245 的五种配置，第 16 页汇总 46 组有效对照。 |
| [答疑 PPT](A036-Voice-Guard-答疑.pptx) · [答疑讲稿](A036-答疑讲稿.md) | 4 页。包括论文可比性、参数选择、配对结果和 p234 试听。 |
| [浏览器离线放映](现场试听版/石锐杰_线上答辩.html) | 下载后用浏览器打开，方向键翻页，空格播放音频。 |
| [五组复核包](VoiceGuard-A036-五组复核.zip) | 含逐组评分、完整步数搜索记录和统计代码。仅需 Python 标准库。 |

在 WPS 放映时点击橙色喇叭，线上共享时开启电脑声音。解压复核包后，在含 `tools` 目录的文件夹执行以下命令。

```bash
python tools/paired_full_report.py --read docs/evidence/2026-12-13-blind/vg-full.json
```

报告共 8 页。在 `latex/` 运行两次 `xelatex report.tex` 可生成 PDF。另有[合成反馈试听](audio/p228-三段合成音.wav)和[完整六段录音](audio/p228-完整六段.wav)，来自 VCTK p228_106 × p226_004，见[样例说明](audio/listening.json)。
