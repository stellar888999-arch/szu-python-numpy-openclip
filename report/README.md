# 实验报告源码与构建

本报告使用课程提供的 `Experiment_Report_Template_SZU_Python2026.zip`，保留深圳大学封面、Objectives / Overview / Implementations / Results / Discussion 五个正文部分、参考文献、附录及教师批阅页。模板作者为 Chao Fan、Kewei Ou，2026-10-21 版本由 Ting Shu 更新。

报告版面采用 10.5 pt 正文与紧凑三栏提交索引，总计 9 页（封面 1 页 + 正文与参考文献、附录 7 页 + 批阅页 1 页），严格满足大项目“正文长度控制在 10 页以内”的要求，正文与附录已写入 GitHub 仓库地址与协作分工说明。

## 文件

- `main.tex`：完整报告正文、公式、代码节选、参考文献与附录。
- `make_figures.py`：从已有结果 JSON 和 Git 历史生成 5 组矢量图、`measured_values.tex` 及三栏 45 笔提交索引 `commit_table.tex`。
- `figs/*.pdf`：排版用矢量图（双编码器结构、10 张演示图库、Recall@1 消融、三组相似度矩阵与错例）。
- `measured_values.tex`：从数值验证结果生成的误差和损失宏。
- `commit_table.tex`：45 处填空的紧凑三栏 Git 提交索引。
- `../output/pdf/2025681092_黄锐涵_OpenCLIP实验报告.pdf`：最终交付 PDF。
- `../output/latex/2025681092_黄锐涵_OpenCLIP报告源码.zip`：与本目录同步打包的独立可编译 LaTeX 源码 ZIP（含 `main.tex`、`measured_values.tex`、`commit_table.tex`、`README.md`、`make_figures.py` 与 `figs/*.pdf`）。

图表内的 G01～G10 对应 `demo_data/cases.json` 的图库顺序。

## 重算实验与图表

在项目根目录执行：

```powershell
python -m pip install -r requirements-report.txt
python verify_numerics.py
python evaluate.py
python report/make_figures.py
```

只重排报告时无须重新推理，可直接使用已保存的矢量图及生成的 TeX 文件。

## 干净检出编译

中文字体优先使用 `Noto Serif CJK SC`，缺失时自动回退至 Windows 宋体 `SimSun`，再回退至 `FandolSong`。以下两种方式均从项目根目录执行并自动创建所需输出目录：

**方式 1：XeLaTeX（编译两遍）**

```powershell
Push-Location report
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
Pop-Location
New-Item -ItemType Directory -Force output\pdf | Out-Null
Copy-Item report\main.pdf "output\pdf\2025681092_黄锐涵_OpenCLIP实验报告.pdf" -Force
```

**方式 2：Tectonic**

```powershell
Push-Location report
New-Item -ItemType Directory -Force build | Out-Null
tectonic -X compile main.tex --outdir build
Pop-Location
New-Item -ItemType Directory -Force output\pdf | Out-Null
Copy-Item report\build\main.pdf "output\pdf\2025681092_黄锐涵_OpenCLIP实验报告.pdf" -Force
```

也可将 `report/` 目录中除 `build/` 外的全部文件上传 Overleaf 并选择 XeLaTeX 编译。
