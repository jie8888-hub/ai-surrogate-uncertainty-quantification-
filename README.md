# AI Surrogate Model + Uncertainty Quantification (2 nm GAAFET)

AI 辅助的 **代理模型构建（神经紧凑模型 NCM）** 与 **不确定性量化（Conformal Prediction）** 探索，
以 2 nm GAAFET 器件为工程案例。本仓库包含可复现代码、数据可视化与简要实验报告。

- 基础数据/预训练模型来自教程：`https://github.com/LiorLyu/Tutorial_NCM-CP`
- 实验报告：**`REPORT.md`**
- Prompt 记录与设计：**`PROMPTS.md`**
- 复现说明：**`RUNBOOK.md`**

## 内容一览

| 部分 | 脚本 | 产出 |
|---|---|---|
| ① 数据分析与可视化 | `code/analyze_data.py` | `figs/fig_data_overview.png` 等 4 图 + `results/data_summary.json` |
| ② Part I 数据效率 | `code/run_data_efficiency.py` + `plot_data_efficiency.py` | `results/results_part1.csv` + 2 图 |
| ③ Part II 改进 CP | `code/run_improved_cp.py` + `plot_improved_cp.py` | `results/improved_cp_metrics.json`、`matched_coverage.csv`、`conditional_coverage.csv` + 2 图 |

## 快速结论
- **Part I**：更聪明的采样**无法显著超越随机**；决定跨几何泛化的是覆盖到的**几何 config 数**，不是采样策略的"高级程度"。随机 ~4% 数据即逼近全量精度。
- **Part II**：等宽 Split CP 在未见 config 上欠覆盖（85%<90%）；**Mondrian / 局部尺度归一化 CP** 在 ~90% 覆盖下平均区间更窄 **15%–22%**。

## 环境
`Python 3.11 + torch 2.6 (CUDA) + numpy 1.26.4 + pandas 2.2.3 + scikit-learn 1.7.2 + matplotlib`。
详见 `RUNBOOK.md` 与 `requirements.txt`。

## 复现（三行）
```bash
conda create -n ncm-cp python=3.11 -y && conda activate ncm-cp
pip install -r requirements.txt
# 先按 RUNBOOK 获取数据（教程仓库），再：
python code/analyze_data.py && python code/run_data_efficiency.py && python code/run_improved_cp.py
```
