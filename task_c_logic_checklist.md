# Task C: Feature Importance Analysis 逻辑检查清单

## 目标
利用预训练的树模型（RandomForest / GradientBoosting / XGBoost）分析 9 个心理特征的重要性，并输出 CSV、图表、Markdown 报告。

---

## Step-by-Step 检查

### Step 1: 数据加载与合并
- ✅ 输入文件：`fundamental_train_v3.csv`、`fundamental_ml_features_valid_v1.csv`、`fundamental_ml_features_test_v1.csv`
- ✅ 函数：`load_and_merge_dataframes()`
- ✅ 行为：逐个 CSV 读取（UTF-8），打印行数，合并成一个 DataFrame（concat）
- ✅ 样本量：233,603（合并后）

### Step 2: 列校验
- ✅ 函数：`verify_required_columns()`
- ✅ 必需列：`true_label` + 9 个心理特征列
- ✅ 缺失处理：若特征列缺失 → 填 0；若 `true_label` 缺失 → 抛错

### Step 3: 模型加载
- ✅ 函数：`load_models()`
- ✅ 支持特征重要性的模型：`RandomForest`, `GradientBoosting`, `XGBoost`
- ✅ 校验：确保模型对象具有 `feature_importances_`
- ✅ 错误处理：文件缺失或无法加载时提示

### Step 4: 提取特征重要性
- ✅ 函数：`extract_feature_importance()`
- ✅ 对每个模型提取 `model.feature_importances_`
- ✅ 可选：`--normalize` 参数可将每个模型的重要性归一化
- ✅ 聚合：对所有模型的重要性向量取均值
- ✅ 输出：包含 `rank`, `feature`, `importance` 的 DataFrame

### Step 5: 结果展示
- ✅ 控制台打印：按重要性排序的表格
- ✅ 可选提示：归一化总和

### Step 6: 结果输出
- ✅ CSV：`feature_importance_results.csv`
- ✅ 可视化图表：`feature_importance_plot.png`（水平条形图，保存至结果目录）
- ✅ Markdown 报告：`feature_importance_analysis.md`（包含模型列表、特征列表、排序表、Top 3 分析、关键发现、方法说明）

### Step 7: 总结信息
- ✅ 控制台输出：模型数量、特征数量、Top 3 特征
- ✅ 日志提示：所有关键步骤都有明确打印信息

---

## 关键逻辑验证点

| 检查项 | 状态 | 说明 |
|--------|------|------|
| 数据源完整性 | ✅ | 3 个 CSV 均成功加载并合并 |
| 特征列验证 | ✅ | 自动填补缺失特征；关键列缺失即报错 |
| 模型加载 | ✅ | 仅加载支持 `feature_importances_` 的模型 |
| 特征重要性提取 | ✅ | 从每个模型提取，支持可选归一化 |
| 聚合策略 | ✅ | 采用简单平均，避免单模型偏差 |
| 输出物生成 | ✅ | CSV + 图表 + Markdown 完整生成 |

---

## 建议 & 潜在扩展
1. **按来源拆分**：`analyze_by_source()` 目前未使用，可扩展为 explicit vs implicit 单独分析（需重训或使用 SHAP/permutation importance）。
2. **更多模型**：如需加入非树模型，可扩展为使用 SHAP / permutation importance。
3. **可选参数**：可增加 `--include-models` 参数控制参与分析的模型集合。

---

## 当前逻辑状态
✅ Task C 逻辑自洽，数据校验、模型加载、特征重要性提取与输出流程全部正常，满足机器学习分析规范。

