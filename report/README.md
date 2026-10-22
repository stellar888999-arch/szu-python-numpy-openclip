# 实验报告源码与构建

本报告使用用户提供的 `Experiment_Report_Template_SZU_Python2026.zip`，保留深圳大学封面、Objectives / Overview / Implementations / Results / Discussion 五个正文部分，以及教师批阅与成绩评定页。模板作者为 Chao Fan、Kewei Ou，2026-10-21 版本由 Ting Shu 更新。

封面信息：黄锐涵，2025681092，人工智能（IEEE荣誉班）；学院与指导教师沿用课程模板的人工智能学院、舒婷。封面日期设为本次成稿日期 2026-10-22，实际提交日期不同可在 `main.tex` 修改。

## 文件

- `main.tex`：完整报告正文、公式、代码节选、参考文献。
- `make_figures.py`：从已有结果 JSON 和 Git 历史生成图表与数据。
- `figs/*.pdf`：排版用图表，包含双编码器结构、全图库图片、Recall@1 消融、三组相似度矩阵与错例。
- `measured_values.tex`：从数值验证结果生成的误差和损失宏。
- `commit_table.tex`：45 个填空的提交索引。
- `../output/pdf/2025681092_黄锐涵_OpenCLIP实验报告.pdf`：最终 PDF。

图表内的 G01～G10 对应 `demo_data/cases.json` 的图库顺序。

## 重算实验与图表

在项目根目录执行：

```powershell
python -m pip install -r requirements-report.txt
python verify_numerics.py
python evaluate.py
python report/make_figures.py
```

只重排报告时，无须重新推理，直接使用已保存的图表及生成的 TeX 文件。

排版字号按角色统一：正文 12 pt，一级标题 17.28 pt，二级标题 14.4 pt，图表标题与表格内容 10.95 pt，代码 10 pt。封面栏目标签 17.28 pt、填写内容 14.4 pt；相同层级不单独缩放。5 张图使用与正文版心相同的物理宽度，图内同类标签使用相同字号。PDF 使用的 72 dpi point 与 TeX point 有约 0.4% 的换算差异。

## 编译

进入本目录，使用 XeLaTeX 编译两次：

```powershell
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

或者使用：

```powershell
tectonic main.tex
```

也可将本目录中除 `build/` 外的全部文件上传 Overleaf 并选择 XeLaTeX。中文字体优先使用模板的 Noto Serif CJK SC，其次使用 Windows 宋体，最后回退到 TeX 发行版的 Fandol 字体。英文与等宽字体使用 TeX 自带字体文件，避免依赖系统字体名称识别。

交付的 LaTeX 源码 ZIP 已含编译所需的全部图表和生成数值，可以直接解压编译。若需重新执行 `make_figures.py`，应回到完整项目，使用相邻的评估 JSON 与 Git 历史。

报告中未放入尚未确定的 GitHub 地址；GitHub 按用户要求在报告完成后另行处理。报告中的 10 对样本评估与完整数据集泛化能力有明确区分，所有结果以随附 JSON 为依据。
