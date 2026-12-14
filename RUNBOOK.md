# RUNBOOK — 一键复现

## 0. 环境
```bash
conda create -n ncm-cp python=3.11 -y
conda activate ncm-cp
pip install -r requirements.txt      # CPU 版 torch 即可跑通
# 如需 GPU 加速（推荐，跑 1M 行数据效率实验）：
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

## 1. 获取数据与预训练模型
本仓库**不包含**大数据文件（体积 >100 MB）。从教程仓库获取：
```bash
git clone https://github.com/LiorLyu/Tutorial_NCM-CP.git
# 解压大数据集与 GNN 权重：
cd Tutorial_NCM-CP/Compact_Model      && xz -dk n_iv_multi_config.csv.xz
cd ../CP_for_Surrogate_models         && xz -dk gnn_pack.pt.xz
```
然后把本仓库的 `code/` 脚本中顶部路径变量改为你的 `Tutorial_NCM-CP` 路径：
- `code/analyze_data.py`、`code/run_data_efficiency.py` 中的 `COMPACT_DIR`
- `code/run_improved_cp.py` 中的 `CP_DIR`

（或设置环境变量 `TUTORIAL_DIR`，脚本会优先读取。）

## 2. 运行
```bash
# ① 数据分析（4 图 + summary）
python code/analyze_data.py

# ② Part I 数据效率（冻结测试集 + 4 采样策略）
python code/run_data_efficiency.py --budgets 3000 10000 30000 --seed 7
python code/plot_data_efficiency.py

# ③ Part II 改进 CP（Mondrian / 归一化）
python code/run_improved_cp.py --alpha 0.1
python code/plot_improved_cp.py
```
所有产物写入 `results/` 与 `figs/`。

## 3. 关键约定（保证可复现 / 公平）
- **固定随机种子**：默认 `seed=7`，采样与训练均受控。
- **冻结测试集**：Part I 按几何 config 整组留出 26 个未见 config，保存于运行时生成的 `fixed_split.json`，所有策略共用。
- **不重训练代理**：Part II 全部为对冻结 GNN 的后处理。

## 4. 运行环境实测
- GPU：NVIDIA RTX 3080 Laptop（17.2 GB），torch 2.6.0+cu124。
- Part I 全 sweep（12 个模型）约 1.5 分钟；Part II 后处理 < 10 秒。

## 5. 推送到你自己的 GitHub 仓库
若你的网络能直连 GitHub：
```bash
git init && git add . && git commit -m "init"
git branch -M main
git remote add origin https://github.com/<owner>/<repo>.git
git push -u origin main
```
若 `git push` 被网络阻断（常见于受限网络），用 REST API 推送（无需 git 协议）：
```bash
set GITHUB_TOKEN=<有 repo 权限的 PAT>
python scripts/push_repo.py --owner <owner> --repo <repo> --dir .
```
`scripts/push_repo.py` 会自动处理空仓库（先建初始 README 再整包提交）。
