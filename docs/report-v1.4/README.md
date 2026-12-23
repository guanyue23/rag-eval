# 项目总结报告 v1.4 源文件

- 阅读版：[项目总结-RAG检索问答系统-v1.4.pdf](../../项目总结-RAG检索问答系统-v1.4.pdf)
- 正文：`main.tex`；导言区：`preamble.tex`。报告共 15 页。

## 重新编译

需要 XeLaTeX（排版引擎）、系统字体 SimSun（宋体），以及 TeX 发行版中的 booktabs、enumitem、environ、titlesec、xcolor 等宏包。在本目录连续运行三遍，让目录和页码稳定：

```powershell
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```
