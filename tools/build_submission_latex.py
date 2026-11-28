"""Create a portable XeLaTeX source tree from the same final report manuscript."""
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables/final-2026-11-28/latex"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    text = (ROOT / "docs/30_最终课程报告.md").read_text(encoding="utf-8")
    text = text.split("\n", 1)[1].lstrip()
    # The title block is supplied as LaTeX metadata, while the manuscript stays shared.
    start = text.index("## 摘要")
    text = text[start:]
    text = text.split("## 参考资料", 1)[0]
    text = re.sub(r"^## \d+ ", "# ", text, flags=re.MULTILINE)
    text = text.replace("## 摘要", "# 摘要 {.unnumbered}")
    text = text.replace("本组按此前确认的非开源选题范围完成 A036 单篇复现。", "本组按此前确认的非开源选题范围完成 A036 单篇复现。")
    text = text.replace("原论文入口为 https://www.ijcai.org/proceedings/2023/535 。", "原论文见文献 [@li2023voiceguard]。")
    text = text.replace("使用可获取的 AdaIN-VC 和独立预训练评估器。", "使用可获取的 AdaIN-VC [@adainvc] 和独立预训练评估器。")
    old = "攻击采用公开代码的参数化 delta = 2 epsilon tanh(w)。说话人目标为 Lvc = MSE(Es(H(x+delta)), Es(H(y))) - 0.1 MSE(Es(H(x+delta)), Es(H(x)))，y 为注册库中相对目标最不相似的人物参考。第一阶段优化嵌入目标，第二阶段加入 Lmask = mean(ReLU(PSD(delta) - theta(x)))。"
    new = r"""攻击采用公开代码的参数化

$$\delta = 2\epsilon\tanh(w).$$

说话人目标为

$$\begin{aligned}
\mathcal{L}_{\mathrm{vc}}={}&\operatorname{MSE}\big(E_s(H(x+\delta)),E_s(H(y))\big)\\
&-0.1\operatorname{MSE}\big(E_s(H(x+\delta)),E_s(H(x))\big).
\end{aligned}$$

其中 $y$ 为注册库中相对目标最不相似的人物参考。第一阶段优化嵌入目标，第二阶段加入心理声学掩蔽损失

$$\mathcal{L}_{\mathrm{mask}}=\operatorname{mean}\left[\operatorname{ReLU}\left(\operatorname{PSD}(\delta)-\theta_x\right)\right].$$

"""
    assert old in text
    text = text.replace(old, new)
    text = text.replace("形式为 baseline + lambda * (candidate - baseline)。", "统一混合形式为\n\n" + r"$$x_{\mathrm{blend}}=x_{\mathrm{base}}+\lambda(x_{\mathrm{candidate}}-x_{\mathrm{base}}).$$" + "\n\n")
    text = text.replace("本组固定官方 VQMIVC 实现和 ParallelWaveGAN 声码器作迁移诊断。", "本组固定官方 VQMIVC 实现 [@vqmivc] 和 ParallelWaveGAN 声码器作迁移诊断。")
    figures = {
        "figures/2026-11-09/01_quality_comparison.png": "initial-quality.png",
        "figures/final-2026-11-28/independent-comparison.png": "independent-comparison.png",
        "figures/final-2026-11-28/paired-uncertainty.png": "paired-uncertainty.png",
        "evidence/2026-11-28-https/results.png": "https-results.png",
    }
    for old_path, name in figures.items():
        shutil.copyfile(ROOT / "docs" / old_path, OUT / "figures" / name)
        text = text.replace(old_path, "figures/" + name)
    # Use the explanatory paragraph as the actual figure caption, once.
    text = re.sub(r"!\[[^\]]*\]\(([^)]+)\)\s*\n\s*图 \d+ ([^\n]+)",
                  lambda match: f"![{match[2]}]({match[1]})", text)
    (OUT / "manuscript.md").write_text(text, encoding="utf-8")
    bib = r"""@inproceedings{li2023voiceguard,
  author = {Li, Jingyang and Ye, Dengpan and Tang, Long and Chen, Chuanxi and Hu, Shengshan},
  title = {Voice Guard: Protecting Voice Privacy with Strong and Imperceptible Adversarial Perturbation in the Time Domain},
  booktitle = {Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence},
  pages = {4812--4820},
  year = {2023},
  url = {https://www.ijcai.org/proceedings/2023/535}
}
@misc{adainvc,
  author = {{AdaIN-VC authors}},
  title = {Adaptive Voice Conversion Official Implementation},
  howpublished = {GitHub repository},
  url = {https://github.com/jjery2243542/adaptive_voice_conversion},
  note = {Accessed 2026-11-28}
}
@misc{vqmivc,
  author = {{Wendison}},
  title = {VQMIVC Official Implementation},
  howpublished = {GitHub repository, commit 851b4f5ca5bb60c11fea6a618affeb4979b17cf3},
  url = {https://github.com/Wendison/VQMIVC},
  note = {Accessed 2026-11-28}
}
"""
    (OUT / "references.bib").write_text(bib, encoding="utf-8")
    metadata = """---
title: Voice Guard 语音隐私主动防御课程报告
subtitle: A036 语音识别与合成课程大作业 组号尚未分配
author:
  - 石锐杰 2665（组长）
  - 张书瑞 1984
date: 2026 年 11 月 28 日
documentclass: ctexart
classoption:
  - UTF8
  - zihao=-4
  - fontset=none
papersize: a4
geometry:
  - left=23mm
  - right=23mm
  - top=24mm
  - bottom=24mm
mainfont: Times New Roman
CJKmainfont: SimSun
sansfont: Arial
monofont: Consolas
colorlinks: true
linkcolor: black
urlcolor: teal
citecolor: black
linestretch: 1.25
toc: true
toc-depth: 2
numbersections: true
biblio-style: plainnat
---

"""
    (OUT / "manuscript.md").write_text((metadata + text).rstrip() + "\n", encoding="utf-8")
    header = r"""\usepackage{fancyhdr}
\usepackage{float}
\usepackage{caption}
\captionsetup{font=small,labelfont=bf}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small Voice Guard 课程报告}
\fancyhead[R]{\small A036}
\fancyfoot[C]{\thepage}
\setlength{\headheight}{15pt}
\setlength{\emergencystretch}{3em}
\setcounter{topnumber}{2}
\renewcommand{\topfraction}{0.9}
\renewcommand{\textfraction}{0.08}
\renewcommand{\floatpagefraction}{0.8}
\AtBeginDocument{\renewcommand{\refname}{参考文献}}
"""
    (OUT / "header.tex").write_text(header, encoding="utf-8")
    subprocess.run(["pandoc", "manuscript.md", "--from=markdown", "--to=latex", "--standalone",
                    "--natbib", "--bibliography=references.bib", "--include-in-header=header.tex",
                    "--output=report.tex"], cwd=OUT, check=True)
    # Keep the source buildable on systems with Noto CJK instead of Windows fonts.
    latex = (OUT / "report.tex").read_text(encoding="utf-8")
    latex = latex.replace(r"\setCJKmainfont[]{SimSun}", r"\IfFontExistsTF{SimSun}{\setCJKmainfont[BoldFont=SimHei]{SimSun}}{\setCJKmainfont{Noto Serif CJK SC}}")
    latex = latex.replace(r"\begin{figure}", r"\begin{figure}[H]")
    for title in ("完整独立验证结果", "课程扩展证据与贡献"):
        latex = latex.replace(r"\section{" + title + "}", "\\clearpage\n\\section{" + title + "}")
    (OUT / "report.tex").write_text(latex, encoding="utf-8")
    (OUT / "README.md").write_text("""# LaTeX 实验报告

最终数据与 `docs/30_最终课程报告.md` 一致，LaTeX 版另外提供排版公式、目录与 BibTeX 引文。

使用 XeLaTeX，依次运行：

```bash
xelatex -interaction=nonstopmode -halt-on-error report.tex
bibtex report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```

也可使用 `latexmk -xelatex report.tex`。需要 ctex、fontspec、xeCJK、natbib、longtable、booktabs、hyperref、fancyhdr 等标准宏包。默认使用 Windows 的 SimSun 和 Times New Roman；其他系统安装这些字体或在 report.tex 中替换为可用字体。图片均在 figures/，应与源文件一起保留。参考文献在 references.bib。

`report.tex` 可直接编辑，`manuscript.md` 是转换前正文，`header.tex` 是生成时的附加样式；编译 report.tex 不需要 Pandoc。组号尚未分配，成员为石锐杰 2665（组长）与张书瑞 1984。
""", encoding="utf-8")
    print(OUT / "report.tex")


if __name__ == "__main__":
    main()
