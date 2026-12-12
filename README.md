# NumPy OpenCLIP ViT-B-32 双向图文检索

GitHub 仓库：[stellar888999-arch/szu-python-numpy-openclip](https://github.com/stellar888999-arch/szu-python-numpy-openclip)。

深圳大学《Python程序设计》课程大项目。

在课程学生框架上，使用基础 NumPy 运算完成实际微调 OpenCLIP ViT-B-32 的图像与文本 Transformer 推理，支持文字检索图片、图片检索 caption，以及对称 CLIP 对比损失计算。9 道练习的 **45 处步骤填空均已完成，每处有单独的 Git 提交**。

## 快速运行

建议 Python 3.12。以下命令均在本目录执行：

```powershell
python -m pip install -r requirements.txt
python test.py --check
python test.py --interactive
```

运行前，将课程提供的 `Python_Final_Project.zip` 中的 `Python_Final_Project/openclip.npz` 提取到本目录。权重约 585 MiB，含 151,277,313 个 FP32 参数及原始 BPE merges；为保持原始权重与 Git 仓库分离，未将权重提交到 Git。代码不会自动下载模型，也不需要安装 PyTorch、open_clip、SciPy、regex 或 ftfy。

默认运行 `python test.py` 也会进入交互模式。直接输入文字或粘贴图片路径，输入 `q` 退出；`text:...`、`image:...` 前缀也受支持。模型和图库在启动时加载一次。

单次查询与结果导出示例：

```powershell
python test.py --text "a panda relaxing"
python test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python test.py --text "a panda relaxing" --output results
```

文搜图输出一条最佳图片路径；图搜文输出最佳 caption 和 headline。`--output` 保存图片、文字和 JSON 结果。程序总会返回候选中的最高分项；当图库没有相符内容时，也会返回一个结果，因此“有返回”不代表匹配正确。

## 实现内容

模型推理仅使用 NumPy；Pillow 负责图像 I/O 与预处理，Python 标准库负责文本、文件和标量数学计算。

- `preprocess_image.py`：已提供的缩放、中心裁剪、像素归一化与 CHW 排列。
- `preprocess_text.py`：已提供的原始 BPE、77 位 token 序列、SOT/EOT 与截断。
- `image_encoder.py`：TODO-01～06，共 34 处；切块、拆头、多头注意力、Pre-norm 残差块、CLS 和图像输出。
- `text_encoder.py`：TODO-07，共 4 处；因果 Transformer、首个 EOT 池化与文本投影。
- `clip.py`：TODO-08～09，共 7 处；相似度与稳定双向对比损失，保留已提供的加载和排序逻辑。
- `test.py`：原始命令行入口及参考检查程序。
- `evaluate.py`：全演示图库排名评估与文本输入消融。
- `verify_numerics.py`：参考误差和独立小例／不变性验证。
- `test_edge_cases.py`：标准库 `unittest` 自动化测试（6 项核心算子边界测试 + 1 项缺失图片路径快速报错测试 + 1 项本地权重 CLI `--output` 导出集成测试，共 8 项）。

图像输入为 `[B,3,224,224]`，分为 49 个 32×32 patch，再加入 CLS。文本输入为 `[B,77]`，词表大小为 49,408。两路均有 12 层 Transformer，输出 `[B,512]` 单位向量。图像宽度为 768、12 个头；文本宽度为 512、8 个头。实际权重使用普通 erf GELU，最终投影不转置，文本仅使用因果掩码。

## 实验验证

```powershell
python test.py --check
python verify_numerics.py
python evaluate.py
python -m unittest discover -v
```

实测环境：Windows 11，AMD Ryzen 9 8945HX，Python 3.12.10、NumPy 2.2.6、Pillow 12.3.0，CPU 推理。

- 原始 token 与参考完全一致；图像和文本向量最大绝对误差分别约为 `4.545e-7`、`2.310e-7`。
- `test.py --check` 的 10 个指定案例全部通过；`python -m unittest discover -v` 的 8 项单元与 CLI 测试全部通过（无权重文件时仅自动跳过 CLI 导出项，其余 7 项仍可运行）。
- 切块顺序、标量注意力参考、因果未来不变性、双残差、首个 EOT、损失闭式值及稳定性、真实文本 EOT 后扰动、真实图像合批一致性共 8 项补充检查通过。
- caption+headline 与仅 caption：两个方向的 Recall@1 均为 100%。
- 仅 headline：文搜图 Recall@1 为 60%、MRR 为 0.7417；图搜文 Recall@1 为 80%、MRR 为 0.8533；两者 Recall@5 均为 100%。

结果文件：

- [评估说明](evaluation/README.md)
- [全部排名、相似度矩阵、Top-3、源码与权重散列](evaluation/results.json)
- [数值验证实测数据](evaluation/numerical_validation.json)

默认图库只有 **10 对经过挑选的微调成功案例**，不是已确认独立于训练集的测试集。三组消融使用同一批样本；这些结果不能代表完整数据集准确率。候选数为 10 时 Recall@10 必然为 100%，没有区分能力。

## 数据范围

`data.csv` 保存 20,000 条来源记录；`demo_data/` 包含当前可直接运行的 10 张图片、案例及参考结果。

原始框架保留 `--full-gallery` 和 `demo_data/rebuild.py`，但当前课程包没有附带它们需要的完整 `datasets/`、教师图库特征或 `demo_data/data.csv`。因此默认演示与评估不依赖这两种恢复／扩展入口，也不声称已完成 20,000 候选测试。不要删除现有 `demo_data/images/`、`cases.json` 或 `reference.npz` 后再依赖恢复脚本重建。

## 实验报告

报告采用课程提供的 `Experiment_Report_Template_SZU_Python2026.zip`，按评分细则四节顺序（任务与方法、可复现性、结果与证据、分析与反思）组织，保留封面、参考文献、45 笔提交附录及教师批阅页；正文与参考文献、附录合计 **6 页**（总计 8 页含封面与批阅页），严格满足“正文长度控制在 10 页以内”的要求。

- 最终 PDF：`output/pdf/2025681092_黄锐涵_OpenCLIP实验报告.pdf`
- 同步 LaTeX 源码包：`output/latex/2025681092_黄锐涵_OpenCLIP报告源码.zip`（与 `report/` 当前源码、提交索引和矢量图逐文件一致，可直接解压编译）
- LaTeX 主文件：`report/main.tex`
- 图表与复现说明：[report/README.md](report/README.md)

报告依赖 `xeCJK` 字体 `Noto Serif CJK SC`（未安装时自动回退 Windows 宋体 `SimSun` 或 `FandolSong`）。图表重算另需 Matplotlib；以下编译命令均从项目根目录执行，兼容干净检出（自动创建被忽略的 `report/build/` 与 `output/pdf/`）：

```powershell
# 重算图表（可选）
python -m pip install -r requirements-report.txt
python report/make_figures.py
```

**方式 1：使用 XeLaTeX（编译两遍）**

```powershell
Push-Location report
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
Pop-Location
New-Item -ItemType Directory -Force output\pdf | Out-Null
Copy-Item report\main.pdf "output\pdf\2025681092_黄锐涵_OpenCLIP实验报告.pdf" -Force
```

**方式 2：使用 Tectonic**

```powershell
Push-Location report
New-Item -ItemType Directory -Force build | Out-Null
tectonic -X compile main.tex --outdir build
Pop-Location
New-Item -ItemType Directory -Force output\pdf | Out-Null
Copy-Item report\build\main.pdf "output\pdf\2025681092_黄锐涵_OpenCLIP实验报告.pdf" -Force
```

## Git 记录

原始框架提交为 `76d8d9c`。其后的 45 个 `feat: TODO-XX Step N` 提交分别补全一处填空。评估与报告作为后续独立提交，不改写填空提交历史。

```powershell
git log --reverse --oneline
git show 74e7522
```

课程框架、模型和样本由课程资料提供；报告中所用图片来自随包演示数据，来源文章 URL 保存在 `demo_data/cases.json`。本仓库未额外声明对这些第三方素材的授权。
