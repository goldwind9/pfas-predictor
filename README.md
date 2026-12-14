# PFAS 理化性质与毒性预测程序

`pfas_predictor` 是一个可复现的 QSAR/QSPR 工具：输入一个或多个 SMILES，输出 PFAS 及其转化产物的关键理化性质、环境归趋和毒性端点预测，并同时给出 **90% 共形预测区间/集合、适用域（Applicability Domain, AD）、最近邻类似物和 PFAS 训练覆盖等级**。

> 预测不是实验事实。请务必阅读本文的“局限性与使用建议”，尤其是训练数据较少的端点。

## 1. 覆盖的端点

共 24 个端点（具体以 `models/training_summary.csv` 和 `python -m pfas.cli list` 为准）：

- **理化性质**：logKow（辛醇-水分配系数）、水溶解度 logWS、蒸气压 logVP、亨利常数 logHL、酸性/碱性 pKa、熔点 MP、沸点 BP、有机碳吸附系数 logKoc、辛醇-空气分配系数 logKoa。
- **环境归趋**：鱼类生物富集因子 logBCF、OH 自由基反应速率 logOH、生物降解半衰期 logHalfLife、快速生物降解性 readyBiodeg。
- **毒性**：大鼠口服急性毒性 LD50、由 LD50 派生的 GHS 急性毒性类别、雌激素受体（ER）结合/激动/拮抗活性、雄激素受体（AR）结合/激动/拮抗活性、鱼类急性 LC50、水蚤急性 EC50。

输出还会自动派生便于风险筛选的量：Kow、WS(mg/L)、VP(Pa)、无量纲亨利常数 H、BCF、Koc、OH 半衰期、logD(pH 5.5/7.4)、热力学推导的 logKoa 等。

## 2. 数据来源

- NIEHS/OPERA 2.9 QSAR-ready 训练数据：<https://github.com/NIEHS/OPERA>（`OPERA_Data.zip`）。OPERA 是 EPA/NIEHS 支持的开放式 QSAR 套件，数据集包括 logKow、WS、VP、HL、MP、BP、KOC、KOA、BCF、AOH、Biodeg、RBiodeg、pKa、CATMoS、CERAPP、CoMPARA 等。
- AquaSSD PFAS 水生生态毒性整理数据（来自 EPA ECOTOX）：<https://doi.org/10.5281/zenodo.23266504>。
- 项目工作区中的 PFAS 转化产物清单、CTS 产物树和既有研究物质用于生成 `data/inventory/workspace_pfas_inventory.csv`（597 个去重结构）。

所有原始数据均为公开数据的整理版本；训练/测试划分优先使用 OPERA 提供的官方划分。没有官方划分的端点（pKa、CERAPP、CoMPARA、AquaSSD）由程序使用固定随机种子做 80/20 分层或随机划分。

## 3. 方法摘要

- **标准化**：RDKit 解析、最大有机片段保留、常见电荷中和；按标准化 SMILES 去重。
- **特征**：216 个 RDKit 2D 描述符（去掉可能数值溢出的 Ipc）+ 56 个 PFAS 专属结构描述符（C/F 数、CF2/CF3、全氟链长、头基类型等）；部分端点再加 512 位 Morgan 指纹（radius 2）。
- **模型**：HistGradientBoosting 或 ExtraTrees；按内部验证在两者之间选择；对小数据集使用带深度限制的 ExtraTrees。对 PFAS 样本按比例加权，防止被大量非 PFAS 数据稀释。
- **验证指标**：回归报告 R²、RMSE、MAE；分类报告 AUROC、AUPRC、Brier、F1、log-loss（多分类还包括 accuracy、macro-F1、quadratic kappa 等）。同时单独报告测试集中 PFAS 子集的指标。
- **不确定性**：回归端点给出 90% 共形预测区间（由交叉验证残差标定）；分类端点给出共形预测集合。PFAS 子集样本足够时使用 PFAS 专属校准分位数。
- **适用域**：查询结构与训练集最近邻的 Morgan 指纹 Tanimoto 相似度：high ≥ 0.55，medium 0.35–0.55，low < 0.35。同时给出描述符越界比例、最近邻目标值和综合置信度。

完整验证结果见 `reports/PFAS预测模型验证与使用报告.docx`、`reports/validation_report.md`、`models/training_summary.csv`。

### 3.1 验证结果摘要（测试集）

以下为官方/固定测试集上的主要指标（PFAS 列是测试集中按结构识别的 PFAS 子集）：

| 端点 | PFAS 测试数 | 整体 R² / AUROC | PFAS R² / AUROC | 整体 RMSE / AUPRC | PFAS RMSE / AUPRC | PFAS 覆盖等级 |
|---|---:|---:|---:|---:|---:|---:|
| logKow | 74 | 0.929 | 0.859 | 0.483 | 0.550 | 较好 |
| logWS | 24 | 0.893 | 0.803 | 0.753 | 1.170 | 中等 |
| logVP | 32 | 0.928 | 0.941 | 0.950 | 1.071 | 中等 |
| MP (°C) | 64 | 0.827 | 0.821 | 42.1 | 46.0 | 较好 |
| BP (°C) | 61 | 0.960 | 0.919 | 16.9 | 23.4 | 中等 |
| LD50_oral (log10 mg/kg) | 103 | 0.496 | 0.724 | 0.584 | 0.559 | 较好 |
| logOH | 13 | 0.833 | 0.498 | 0.538 | 0.565 | 有限 |
| GHS_acute | 103 | acc 0.598 | acc 0.621 | QWK 0.436 | QWK 0.791 | 较好 |
| ER_antagonist | 29 | 0.865 | 0.962 | AUPRC 0.376 | AUPRC 0.756 | 中等 |
| AR_binding | 13 | 0.913 | 0.861 | AUPRC 0.738 | AUPRC 0.646 | 中等 |
| AR_agonist | 16 | 0.942 | **0.200** | AUPRC 0.874 | AUPRC 0.077 | 中等 |
| ER_binding | 43 | 0.756 | **0.630** | AUPRC 0.607 | AUPRC 0.488 | 中等 |

关键结论：

- logKow、logWS、logVP、MP、BP、LD50_oral 和 GHS 类别在 PFAS 子集上表现较好或可接受，适合优先用于筛选。
- 整体指标好并不保证 PFAS 子集好。**AR_agonist 的整体 AUROC 为 0.942，但 PFAS 子集 AUROC 只有 0.200**；ER_binding 的 PFAS 子集 AUROC 为 0.630，pKa_acid 的 PFAS 交叉验证性能为 poor。这些端点不能用整体指标来证明对 PFAS 有效。
- logHL、pKa_base、logKoa、logBCF、readyBiodeg 的 PFAS 训练样本只有 1–30 个；logHalfLife 的训练集中没有 PFAS；LC50_fish、EC50_daphnia 的总结构只有 42–47 个（训练集 34–38 个）。这些端点的 PFAS 预测只能作为假设生成，必须标注低置信度并优先实验验证。
- 完整的逐端点指标、PFAS 子集指标、PFAS 训练覆盖和 PFAS 子集 OOF 性能见 `models/training_summary.csv` 和报告中的表格。
- 注意：表中测试指标来自仅用训练集拟合的评估模型；最终部署模型用全部标注数据重训，并用全部标注数据的交叉验证残差做共形校准（因此最终校准集包含原测试集，但不影响表中点预测指标；在独立外部数据上使用区间时建议重新校准）。

## 4. 安装

建议使用 Python 3.10+（验证环境为 Python 3.12），并确保 `python` 指向已安装 RDKit、scikit-learn 等依赖的解释器。在 `pfas_predictor` 目录执行：

```bash
python -m pip install -r requirements.txt
```

核心依赖：`rdkit`、`scikit-learn`、`pandas`、`numpy`、`scipy`、`joblib`。`openpyxl` 仅用于读取 `.xlsx` 输入。

## 5. 快速使用

在 `pfas_predictor` 目录下：

```bash
# 查看已训练端点和 PFAS 训练覆盖
python -m pfas.cli list

# 单个分子
python -m pfas.cli predict \
  --smiles "O=C(O)C(F)(F)C(F)(F)C(F)(F)F" \
  --name PFBA \
  --output results/PFBA

# 批量 CSV（需要 smiles 列，可选 name / compound_id）
python -m pfas.cli predict \
  --input data/inventory/workspace_pfas_inventory.csv \
  --output results/inventory

# 只预测部分端点
python -m pfas.cli predict \
  --input my_compounds.csv \
  --endpoints logKow,logWS,logBCF,LD50_oral \
  --output results/selected
```

输出目录包含：

- `predictions_wide.csv`：一行一个分子，适合直接查看或做 Excel 报表；分类端点给出概率/类别，回归端点给出点估计和 90% 区间。
- `predictions_long.csv`：一行一个“分子 × 端点”，包含单位、区间、概率、共形集合、最近邻、Tanimoto 相似度、描述符越界比例、适用域、置信度、训练样本数等。
- `invalid_compounds.csv`：无法解析或无法特征化的输入行（如果存在）。
- `prediction_metadata.json`：运行信息。

## 6. 重新训练

模型文件已随项目提供，一般不需要重新训练。若需要从原始数据重建：

```bash
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/prepare_data.py --skip-opera --map-cas   # 为缺失 CAS 查询 PubChem 并重建水生毒性表
python scripts/train_models.py --force
```

在受限沙箱/权限受限的 Windows 环境中，scikit-learn/joblib 可能因无法创建进程通信管道报 `PermissionError: [WinError 5]`。可在命令前设置 `OMP_NUM_THREADS=1`（并设置 `OPENBLAS_NUM_THREADS=1`），程序会以单线程完成训练。

训练脚本会重新生成 `models/<endpoint>/`、`models/training_summary.csv`。然后重新预测并生成报告：

```bash
python scripts/build_inventory.py   # 仅原始研究工作中需要：从工作区转换产物文件重建清单
python -m pfas.cli predict --input data/inventory/workspace_pfas_inventory.csv --output results/inventory
python scripts/make_report.py
```

普通用户可直接把自己的 SMILES 清单保存为 CSV（含 `smiles` 列）后调用 `python -m pfas.cli predict`，不需要运行 `build_inventory.py`。仓库中已包含示例清单和 597 个结构的预测结果。

> `scripts/make_report.py` 需要 `python-docx`、`openpyxl` 和 Pillow。本工作区运行时中它们位于 DSH 运行时依赖目录；脚本会自动将该目录追加到 `sys.path`。

## 7. 输出字段的关键解释

- 回归端点的 `logKow`、`logWS`、`logVP`、`logHL` 等均为 log10；具体单位见 `models/<endpoint>/metadata.json`。
- 分类端点：二分类给出阳性类概率（ER/AR 为 active 活性，readyBiodeg 为 ready，GHS 为各类别概率）；`conformal_set` 是名义 90% 的预测集合，可能包含多个类别或为空。
- `*_AD` 只由最近邻指纹相似度决定；`*_confidence` 还综合了训练集大小、PFAS 训练覆盖、PFAS 子集交叉验证性能、描述符越界比例和是否 PFAS 查询。
- `pfas_performance`（长表）：按 PFAS 子集交叉验证性能划分的 good / moderate / poor / unknown / none。它是“整体指标是否可外推到 PFAS”的提醒，而不是查询分子的适用域。
- `worst_endpoint_confidence` 是所有端点中的最低置信度；由于部分端点 PFAS 数据极少，它通常偏低，应按端点分别查看。
- `logKoa_derived`：由 logKow 和 logHL 按热力学恒等式 `logKoa = logKow - log10(H_dimensionless)` 推导，与独立 logKoa 模型互为交叉检查。
- `LC50_fish_narcosis_mgL`：经典麻醉基线（不是本程序训练得到的模型），用于判断鱼类急性毒性预测是否远离基线数量级。
- `logD_pH5.5` / `logD_pH7.4`：由预测 logKow 和 pKa 推导的筛选值，未传播 pKa 不确定性；只对可电离基团有明确意义。

## 8. 局限性与使用建议（重要）

1. **PFAS 数据不均衡**：logKow 有约 474 个 PFAS，MP/BP 约有 250–280 个，LD50/ER/AR 约有 140–440 个；但 logKoc、logBCF、logKoa、pKa、logHalfLife、readyBiodeg 和鱼类/水蚤急性毒性的 PFAS 训练样本非常少，部分端点只有 0–30 个。它们的整体验证指标可能尚可，但 PFAS 子集预测属于外推，必须标记为低置信度。
2. **PFAS 判定采用宽定义**：程序将至少含一个完全氟化碳（CF2/CF3 等）的分子都计为 PFAS，因此含 CF3 的药物/农药也会进入 PFAS 训练子集；这不等于全部都是长链全氟烷基物质。查看 `pfas_class`、`pf_nC`、`pf_perfluoro_C` 和最近邻结构可以判断查询物属于哪一类。
3. **数据体系差异**：不同数据库的 PFAS 实验值会因 pH、离子形态、测量方法和物种/温度而不同。本程序拟合 NIEHS/OPERA 2.9 的 QSAR-ready 数据标签；例如部分可电离 PFAS（PFOA/PFOS 等）的 logKow 标定值与某些文献或商业数据库的常用值存在系统性差异。因此应结合 logD/pH、区间和独立数据源理解绝对数值，不要只比较点估计。
4. **不是监管结论**：本程序输出不能替代实验、法规测试或权威模型（如 OPERA 完整版、ECOSAR/TEST、QSAR Toolbox）的交叉验证。对关键决策建议至少做两路独立预测并实验确认。
5. **中性/母体结构假设**：模型在标准化后的中性母体上训练；没有显式建模 pH、盐型、混合物、聚合物、纳米颗粒、半挥发性/表面活性剂胶束效应。pKa/logD 只对可电离基团有意义。
6. **终点覆盖**：未包含 Ames 致突变、致癌性、发育/免疫毒性、慢性水生毒性和生物放大等端点；ER/AR 体外活性不等于体内内分泌毒性。
7. **毒理学不确定性**：GHS 类别由 LD50 阈值派生；LD50 是急性口服大鼠数据；鱼类/水蚤数据来自不同物种、温度、盐度和实验条件，本身离散度较大。使用本程序时请同时关注区间和适用域。
8. **外推风险**：树模型对超出训练范围的超长全氟链可能饱和，Tanimoto 相似度低或描述符越界比例高的分子应视为外推。本程序会同时输出 Tanimoto 和高比例描述符越界的警告，但相似度高的分子仍可能因链长外推出现偏差。建议对这类分子优先实验或采用基于同系物的线性外推核对。

## 9. 目录结构

```
pfas_predictor/
├─ pfas/                    # 核心包：化学标准化、特征、训练、预测、CLI
├─ scripts/                 # 数据下载/整理、训练、清单和报告脚本
├─ data/
│  ├─ raw/                  # OPERA_Data.zip、AquaSSD CSVs、CAS 映射
│  ├─ processed/            # 端点 CSV 与分子特征缓存
│  └─ inventory/            # 工作区 PFAS 结构清单
├─ models/<endpoint>/       # 模型、元数据、校准分位数、参考集
├─ results/inventory/       # 工作区 597 个结构的预测结果
├─ reports/                 # 中文验证报告、Excel 汇总和图
└─ tests/                   # 单元测试
```

## 10. 引用与链接

- NIEHS/OPERA：<https://github.com/NIEHS/OPERA>
- AquaSSD PFAS 生态毒性数据：<https://doi.org/10.5281/zenodo.23266504>
- RDKit：<https://www.rdkit.org/>
- scikit-learn：<https://scikit-learn.org/>
