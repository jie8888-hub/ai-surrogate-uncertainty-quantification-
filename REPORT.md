# 实验报告：AI 辅助的代理模型构建与不确定性量化（2 nm GAAFET）

> 配套作业：Coding Assignment AIfor3DIC2026。所有结论均由 `code/` 下脚本、冻结测试集与固定随机种子产出，
> 原始指标见 `results/`，图见 `figs/`。一键复现见 `RUNBOOK.md`。

---

## 0. 一句话概览

| 问题 | 结论 |
|---|---|
| **Part I**：用更聪明的采样 + 更少数据能否逼近全量精度？ | **不能显著超越随机**。随机/偏置分层采样在 ~30k（约占训练池 4%）即达 y-R²=0.9994（全量基线 0.99995）；而"按整条 IV 曲线/设计空间选 device"的策略在同等点数下因 **几何 config 多样性不足** 反而大幅更差。**决定精度的是几何 config 的覆盖数，而非采样是否"高级"。** |
| **Part II**：相同覆盖率下能否得到更窄区间？ | **能**。传统等宽 Split CP 在未见 config 上只覆盖 **85.1%**（低于 90% 目标）；按 Id 量级分箱的 **Mondrian CP** 与 **局部尺度归一化 CP** 在测试集达到 **~89–90%** 覆盖的同时，平均区间宽度比 baseline **窄 15%–22%**（等覆盖率对比）。 |

---

## 1. 数据分析与可视化（对应提交要求 1）

数据：`n_iv.csv` = 9,324 行（单几何 IV 扫描）；`n_iv_multi_config.csv` = **1,034,240 行 / 128 组几何**。
见 `figs/fig_data_overview.png`（分布）、`figs/fig_feature_correlation.png`（相关）、`figs/fig_iv_curves.png`（IV 曲线）、`figs/fig_design_space.png`（设计空间）。

关键事实（`results/data_summary.json`）：
- 目标 `y = ln(Id/Vds)` 取值范围 **[−18.21, −7.49]**；对应 Id ∈ [2.3e−9, 3.4e−4] A，跨约 **5 个数量级**。
- 无 NaN；`gm ∈ [8.5e−8, 4.8e−4]`，`gds ∈ [−7.9e−9, 5.6e−4]`，Vds ∈ [0.01, 0.8]。
- 相关热力图：`y` 与偏置 `vg`、几何 `l/eot/tns/wns` 强相关，与 `vs/vb` 基本无关（单片器件）。
- 128 组几何在 (Lg,EOT,Tns,Wns) 上近似正交设计——这决定了**"几何多样性"是泛化的关键自由度**。

> 洞见：Id 跨 5 个数量级 → 误差是**乘性/异方差**的，这直接预示 Part II 中"等宽区间"必然坑（见 §2.2）。

![数据分布](figs/fig_data_overview.png)
![特征相关](figs/fig_feature_correlation.png)
![IV 曲线](figs/fig_iv_curves.png)
![设计空间](figs/fig_design_space.png)

---

## 2. 实验设计与结果对比（对应提交要求 2）

### 2.1 Part I —— 数据效率（`code/run_data_efficiency.py`）

**设计（公平性控制）**：按几何 config **整组冻结**测试集（26 个未见 config，210,080 行）；再整组留出验证集（10 config）；
所有策略在**同一测试集**、同一模型/损失/标准化下评估；采样只在训练池（92 config）内进行，**绝不触碰测试 config**。

**策略**：`random`（逐点随机）、`stratified_bias`（按 vg/vd 分层）、`device_grouped`（随机选 D 个 config 取点）、
`lhs_design`（按 7 维几何空间 LHS 选 D 个 config 取点）。预算 {3k, 10k, 30k}。结果（y-R²，测试集）：

| 策略 | 3k (dev) | 10k (dev) | 30k (dev) |
|---|---|---|---|
| random | **0.933** (92) | 0.9955 (92) | 0.99942 (92) |
| stratified_bias | 0.925 (92) | **0.9957** (92) | **0.99951** (92) |
| device_grouped | 0.271 (6) | 0.889 (20) | 0.99934 (60) |
| lhs_design | 0.647 (6) | 0.878 (20) | 0.99928 (60) |

（`results/results_part1.csv`；曲线见 `figs/fig_part1_r2_vs_n.png`、`fig_part1_mape_vs_n.png`）

![Part I 曲线](figs/fig_part1_r2_vs_n.png)

**结论（核心挑战的答案）**：
- **无法显著超越随机**：`stratified_bias` ≈ `random`（30k 仅高 0.0001），**显式平衡偏置几乎无收益**——因为偏置空间本就已被随机采样均匀覆盖。
- **config 多样性 > 采样"高级程度"**：同为 3k 点，`random` 触达 92 个 config（R²=0.933），而 `device_grouped/lhs` 只覆盖 6 个 config（R² 0.27/0.65）。**决定跨几何泛化的是覆盖到的几何 config 数**，不是"按曲线/设计空间选点"本身。当预算升到 30k、覆盖到 60 个 config 时二者追平。
- **数据效率真实存在**：随机 30k = 训练池的 ~4%，已逼近全量基线（y-R² 0.9994 vs 0.99995）。
- 诚实负结果：在**这份**数据上，"更聪明的采样"不能少用很多数据达到同等精度；这与作业鼓励"有科学价值的失败实验"一致。

### 2.2 Part II —— 改进 Conformal Prediction（`code/run_improved_cp.py`）

**设计**：冻结 GNN 代理（不重训练），全部为后处理。同一 `final_calib`(35 config/8,085 点) 校准、同一 `test`(71 config/16,401 点) 评估；目标覆盖 90%。方法：
- **baseline**：等宽绝对残差 Split CP：`[Î−q, Î+q]`。
- **normalized_scale**：`s=|I−Î|/σ(x)`，`σ` 按 `log10(Î)` 分箱的局部中位残差估计（异方差建模）。
- **mondrian**：按 `log10(Î)` 量级分箱，每箱各自取 conformal 分位数。
- （另有 `normalized_rel`、`norm_rel_mondrian`。）

**结果**（`results/improved_cp_metrics.json` / `matched_coverage.csv`）：

| 方法 | 名义 test 覆盖率 | test 平均宽度 | test 中位宽度 | 等覆盖率(90%)平均宽度 |
|---|---|---|---|---|
| baseline | 0.8515 | 9.62e−6 | 1.12e−5 | 1.306e−5 |
| normalized_rel | 0.8693 | 1.37e−5 | 8.28e−6 | 1.617e−5 |
| **normalized_scale** | 0.8892 | 9.79e−6 | 8.13e−6 | **1.024e−5（−22%）** |
| **mondrian** | **0.8987** | 1.11e−5 | **7.48e−6** | **1.111e−5（−15%）** |

（`figs/fig_conditional_coverage.png`：按 Id 量级分档的条件覆盖率；`figs/fig_width_comparison.png`：等覆盖率宽度对比）

![条件覆盖率](figs/fig_conditional_coverage.png)
![等覆盖率宽度对比](figs/fig_width_comparison.png)

**结论（核心挑战的答案）**：
- **baseline 在未见 config 上系统性欠覆盖（85.1% < 90%）**——等宽区间忽略异方差 + config 漂移。
- **Mondrian 与 normalized_scale 把覆盖率拉回 ~89–90%，且在等覆盖率下平均宽度更窄 15%–22%**，回答"同覆盖率能否更窄"为 **能**。
- 纯相对误差（`normalized_rel`）平均宽度反而变大：大 Id 点被过度加宽——说明尺度必须**按量级分箱估计**而非简单用 `|Î|`。

---

## 3. 核心 Insights 与批判性思考（对应提交要求 3）

1. **"更聪明的采样"不是万能钥匙，覆盖到的 config 数才是硬通货。** 数据效率实验里所有"设计空间/曲线级"招式都没跑赢随机，因为它们牺牲了几何多样性。
2. **误差结构决定 CP 设计。** Id 跨 5 个数量级 ⇒ 乘性/异方差误差 ⇒ 等宽区间必然在两端不可靠；按量级分箱（Mondrian）或局部尺度归一化是低成本的正确解。
3. **名义覆盖率 ≠ 实际覆盖率。** calibration 上 0.90 的覆盖率在 test 掉到 0.85（config 漂移），提醒"整体覆盖达标"并不等于"局部可靠"——这正是进阶探索的 Marginal vs Conditional Coverage。
4. **批判性**：`matched_coverage` 的等覆盖率缩放**用到了测试集**选 γ，属事后分析（oracle），仅用于回答"同覆盖率谁更窄"，**非可直接部署方法**；部署仍以名义 α 校准为准。另：`gm/gds` 的 MAPE 因近零分母不可靠，本文以 R² 为准；单 seed 结论，未做多种子方差（见 `results/` 已存原始值以便复算）。

---

## 4. 代表性 Prompt 与迭代（对应提交要求 4）

详见 `PROMPTS.md`。要点：
- **P1 数据理解**：先喂数据形状/列名，再要"相关+方差分解"，让 AI 先给事实。
- **P2 采样对比 + 冻结测试集**：把"更聪明采样"落到 4 个可比较策略，并硬约束"整组冻结测试集、共用评估"。
- **P3 公平性自检**：要求 AI 自证无泄漏（采样不触测试 config、验证集独立、scaler 只在训练子集 fit）。
- **P4 改进 CP**：约束"不重训练代理、相同校准/测试集、报告名义与等覆盖率两种口径"。
- **迭代**：初始"相对误差 CP"平均宽度反而变宽 → 改为"按量级分箱估尺度"；初始按整条曲线采样在低预算退化为 1 个 config → 改为"预算精确、config 有限但成比例"。

---

## 5. 复现

见 `RUNBOOK.md`。核心：`conda` 环境 + `code/*.py` + 冻结 split + 固定 seed，一条命令产出全部 `results/` 与 `figs/`。
