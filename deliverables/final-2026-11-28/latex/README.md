# LaTeX 实验报告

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
