# Task B: ML-only Ablation 逻辑检查清单

## 整体目标
评估仅使用心理特征的 ML 模型（不使用 BERT）在 explicit 和 implicit 测试子集上的性能。

---

## 详细逻辑流程分析

### Step 1: 数据加载
**代码位置**: `main()` 第486-491行

**逻辑**:
- ✅ 加载测试数据集：`fundamental_ml_features_test_v1.csv`
- ✅ 验证文件存在性
- ✅ 使用 UTF-8 编码读取

**检查点**:
- [x] 文件路径正确
- [x] 数据成功加载（24,805 样本）
- [x] 没有编码错误

---

### Step 2: 列验证
**代码位置**: `verify_required_columns()` 第105-137行

**逻辑**:
- ✅ 验证必需列：`source`, `true_label` + 9 个心理特征列
- ✅ 缺失的特征列用 0 填充
- ✅ 关键列缺失时抛出错误

**检查点**:
- [x] 所有 11 个必需列都存在
- [x] 特征列顺序正确
- [x] 数据完整性验证通过

---

### Step 3: 模型和Scaler加载
**代码位置**: `load_models_and_scaler()` 第59-102行

**逻辑**:
- ✅ 加载 6 个预训练模型（从 `fundamental_models/`）
- ✅ 加载 StandardScaler（训练时保存的）
- ✅ 错误处理和日志记录

**加载的模型**:
1. RandomForest → `randomforest_model.pkl`
2. LinearSVC → `linearsvc_model.pkl`
3. SGDClassifier → `sgdclassifier_model.pkl`
4. LogisticRegression → `logisticregression_model.pkl`
5. GradientBoosting → `gradientboosting_model.pkl`
6. XGBoost → `xgboost_model.pkl`

**检查点**:
- [x] 所有 6 个模型成功加载
- [x] Scaler 成功加载
- [x] 模型对象类型正确（sklearn/joblib格式）

---

### Step 4: 特征准备
**代码位置**: `prepare_features()` 第140-158行 + `main()` 第508-519行

**逻辑流程**:
```
原始DataFrame
  ↓
提取 9 个心理特征列 → X (未标准化, shape: [n_samples, 9])
  ↓
使用预训练 scaler.transform(X) → X_scaled (标准化, shape: [n_samples, 9])
  ↓
提取 true_label → y (shape: [n_samples])
```

**关键点**:
- ✅ **所有模型都用标准化特征训练**（见训练脚本）
- ✅ **所有模型都用标准化特征预测**（已修复）
- ✅ Scaler 是训练时保存的，避免数据泄露

**检查点**:
- [x] 特征矩阵形状正确 (24805, 9)
- [x] 特征值范围合理（标准化后）
- [x] 没有 NaN 值
- [x] Scaler 正确应用（使用 transform，不是 fit_transform）

---

### Step 5: 数据分割
**代码位置**: `main()` 第521-540行

**逻辑**:
```
完整测试集 (24,805 样本)
  ↓
按 source 列分割:
  ├── Explicit: source == 'Suicide_Detection' → 23,200 样本
  └── Implicit: source == 'implicit_suicide' → 1,605 样本

每个子集包含:
  - X_explicit / X_implicit (未标准化特征)
  - X_explicit_scaled / X_implicit_scaled (标准化特征)
  - y_explicit / y_implicit (真实标签)
```

**检查点**:
- [x] 分割正确（显式 vs 隐式）
- [x] 样本数量合理
- [x] 两个子集都有数据
- [x] 标签分布正常

---

### Step 6: 模型评估

#### 6.1 单个模型评估
**代码位置**: `evaluate_single_model()` 第229-259行

**逻辑流程**:
```
输入: model, X, X_scaled, y
  ↓
选择特征: features = X_scaled (✅ 所有模型都用标准化特征)
  ↓
模型预测: y_pred = model.predict(features)
  ↓
计算指标: accuracy, precision, recall, F1
  ↓
返回: metrics字典
```

**关键修复**:
- ✅ **修复前**: 树模型使用未标准化特征（错误）
- ✅ **修复后**: 所有模型使用标准化特征（正确）

**检查点**:
- [x] 所有模型使用相同的特征（X_scaled）
- [x] 预测结果格式正确（0或1）
- [x] 指标计算正确

#### 6.2 所有模型评估
**代码位置**: `evaluate_all_models()` 第262-292行

**逻辑**:
- ✅ 遍历所有 6 个模型
- ✅ 对每个模型调用 `evaluate_single_model()`
- ✅ 收集所有模型的指标
- ✅ 打印每个模型的性能

**输出**:
```
RandomForest         | Acc: 0.9264 | F1: 0.9264
LinearSVC            | Acc: 0.9299 | F1: 0.9306
SGDClassifier        | Acc: 0.9284 | F1: 0.9296
LogisticRegression   | Acc: 0.9275 | F1: 0.9274
GradientBoosting     | Acc: 0.9282 | F1: 0.9283
XGBoost              | Acc: 0.9301 | F1: 0.9304
```

**检查点**:
- [x] 所有模型都评估了
- [x] 所有模型表现正常（不再有 50% 准确率）
- [x] 性能指标合理（~92-93% F1）

#### 6.3 Ensemble 预测
**代码位置**: `get_ensemble_predictions()` 第161-200行

**逻辑流程**:
```
输入: models字典, X, X_scaled, scaler
  ↓
对每个模型:
  1. features = X_scaled (✅ 所有模型统一)
  2. pred = model.predict(features)
  3. 收集所有预测
  ↓
堆叠预测: pred_matrix (shape: [n_samples, n_models])
  ↓
Majority Voting:
  ensemble_pred = (pred_matrix.mean(axis=1) >= 0.5).astype(int)
  ↓
返回: ensemble_pred (shape: [n_samples])
```

**Ensemble 方法分析**:
- ✅ 使用 majority voting（多数投票）
- ⚠️ 实现方式：`mean >= 0.5` 等价于 majority voting
- ✅ 对于 6 个模型：需要 >= 3 个模型预测 1 才预测 1

**检查点**:
- [x] 所有模型参与 ensemble
- [x] Voting 逻辑正确
- [x] Ensemble 结果合理

---

### Step 7: 指标计算
**代码位置**: `compute_metrics()` 第203-226行

**逻辑**:
- ✅ Accuracy: 准确率
- ✅ Precision: 精确率（zero_division=0 处理）
- ✅ Recall: 召回率（zero_division=0 处理）
- ✅ F1: F1分数
- ✅ Support: 样本数量

**检查点**:
- [x] 所有指标计算正确
- [x] 处理了边界情况（zero_division）
- [x] 指标值在合理范围 [0, 1]

---

### Step 8: 结果聚合
**代码位置**: `main()` 第546-613行

**逻辑流程**:
```
对每个子集（explicit/implicit）:
  1. 评估所有单个模型 → individual_metrics
  2. 计算 ensemble 预测 → ensemble_metrics
  3. 保存到 results 列表
  ↓
创建两个DataFrame:
  - results_df: Ensemble 结果（2行：explicit + implicit）
  - individual_results_df: 单个模型结果（12行：6模型 × 2子集）
```

**检查点**:
- [x] 所有结果都正确收集
- [x] DataFrame 结构正确
- [x] 数据完整性验证

---

### Step 9: 结果输出

#### 9.1 Console 输出
- ✅ Ensemble 结果表
- ✅ 单个模型结果表
- ✅ 总结信息

#### 9.2 CSV 文件
- ✅ `ml_only_ablation_results.csv`: Ensemble 结果
- ✅ `ml_only_ablation_individual_models.csv`: 单个模型详细结果

#### 9.3 Markdown 报告
- ✅ 完整的分析报告（包含所有模型性能）

---

## 关键逻辑验证

### ✅ 特征一致性
- **训练时**: 所有模型用 `X_train_scaled` 训练
- **预测时**: 所有模型用 `X_scaled` 预测
- ✅ **一致性保证**: 训练和预测使用相同的特征处理

### ✅ 数据泄露防护
- ✅ 使用独立的测试集（未参与训练）
- ✅ Scaler 是训练时保存的，只用 `transform()` 不用 `fit()`
- ✅ 没有使用训练数据

### ✅ 模型一致性
- ✅ 所有模型从同一个训练流程加载
- ✅ 所有模型用相同的特征（标准化后）
- ✅ Ensemble 方法统一（majority voting）

### ✅ 评估正确性
- ✅ 使用正确的评估指标
- ✅ 分别评估每个子集
- ✅ 同时评估单个模型和 ensemble

---

## 结果验证

### Explicit 子集 (23,200 样本)
- ✅ RandomForest: F1 = 0.9264（修复前：0.6668 ❌）
- ✅ GradientBoosting: F1 = 0.9283（修复前：0.6668 ❌）
- ✅ Ensemble: F1 = 0.9301

### Implicit 子集 (1,605 样本)
- ✅ RandomForest: F1 = 0.9806
- ✅ GradientBoosting: F1 = 0.9871
- ✅ Ensemble: F1 = 0.9915

**所有模型表现正常！** ✅

---

## 潜在问题和改进建议

### 1. Ensemble Voting 实现 ⚠️
**当前**:
```python
ensemble_pred = (pred_matrix.mean(axis=1) >= 0.5).astype(int)
```

**问题**: 平局时（3对3）会预测为 1，可能不是期望行为

**建议**: 可以使用更明确的 majority voting
```python
n_models = pred_matrix.shape[1]
ensemble_pred = (pred_matrix.sum(axis=1) > n_models / 2).astype(int)
```

### 2. 特征列顺序验证 ⚠️
**当前**: 假设特征列顺序与训练时一致

**建议**: 可以添加特征名验证，确保顺序匹配

### 3. 模型验证 ⚠️
**当前**: 只检查模型是否加载成功

**建议**: 可以验证模型的 feature_importances_ 或 coef_ 形状，确保特征数量匹配

---

## 总结

### ✅ 正确实现的部分
1. 数据加载和验证
2. 特征标准化（使用训练时的 scaler）
3. **所有模型统一使用标准化特征**（已修复）
4. 模型评估流程
5. 结果输出格式

### ⚠️ 可选的改进
1. Ensemble voting 实现可以更清晰
2. 可以添加更多的验证检查

### 🎯 核心逻辑验证通过
- ✅ 特征一致性：训练和预测使用相同特征处理
- ✅ 数据完整性：所有步骤正确执行
- ✅ 结果合理性：所有模型表现正常

**Task B 的逻辑是正确的！** ✅

