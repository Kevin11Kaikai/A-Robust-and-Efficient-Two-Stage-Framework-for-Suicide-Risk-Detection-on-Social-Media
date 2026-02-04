# Task B: ML-only Ablation 逻辑流程图

## 完整执行流程

```
开始
  │
  ├─[Step 1] 加载测试数据
  │   └─ fundamental_ml_features_test_v1.csv (24,805 样本)
  │
  ├─[Step 2] 验证列
  │   ├─ 必需列: source, true_label
  │   └─ 9个心理特征列
  │
  ├─[Step 3] 加载模型和Scaler
  │   ├─ 6个预训练模型 (joblib.load)
  │   │   ├─ RandomForest
  │   │   ├─ LinearSVC
  │   │   ├─ SGDClassifier
  │   │   ├─ LogisticRegression
  │   │   ├─ GradientBoosting
  │   │   └─ XGBoost
  │   └─ StandardScaler (训练时保存的)
  │
  ├─[Step 4] 准备特征
  │   ├─ 提取9个心理特征 → X (未标准化)
  │   └─ scaler.transform(X) → X_scaled (标准化)
  │       └─ ⚠️ 关键：所有模型训练时都用标准化特征
  │
  ├─[Step 5] 分割数据
  │   ├─ Explicit: source == 'Suicide_Detection' (23,200)
  │   └─ Implicit: source == 'implicit_suicide' (1,605)
  │
  ├─[Step 6] 评估模型
  │   │
  │   ├─[6.1] 评估单个模型
  │   │   └─ 对每个模型:
  │   │       ├─ 使用 X_scaled 特征 (✅ 所有模型统一)
  │   │       ├─ model.predict(X_scaled) → y_pred
  │   │       └─ 计算指标 (accuracy, precision, recall, F1)
  │   │
  │   ├─[6.2] Ensemble 预测
  │   │   ├─ 收集所有模型的预测
  │   │   ├─ pred_matrix = [所有模型的预测]
  │   │   └─ majority_voting(pred_matrix) → ensemble_pred
  │   │       └─ 方法: mean(axis=1) >= 0.5
  │   │
  │   └─[6.3] 对两个子集分别执行
  │       ├─ Explicit 子集
  │       └─ Implicit 子集
  │
  ├─[Step 7] 聚合结果
  │   ├─ Ensemble 结果 → results_df
  │   └─ 单个模型结果 → individual_results_df
  │
  ├─[Step 8] 保存结果
  │   ├─ ml_only_ablation_results.csv
  │   ├─ ml_only_ablation_individual_models.csv
  │   └─ ml_only_ablation_results.md
  │
  └─ 结束
```

---

## 关键数据流

### 特征处理流程
```
DataFrame (CSV)
  ↓
提取特征列 (9列)
  ↓
X (未标准化) [n_samples, 9]
  ↓
scaler.transform(X)  ← 使用训练时保存的scaler
  ↓
X_scaled (标准化) [n_samples, 9]
  ↓
用于所有模型的预测 ✅
```

### 模型预测流程
```
X_scaled (标准化特征) [n_samples, 9]
  ↓
┌─────────────────────────────────┐
│  遍历所有6个模型                │
├─────────────────────────────────┤
│  每个模型:                      │
│    model.predict(X_scaled)      │
│    → y_pred_i [n_samples]       │
└─────────────────────────────────┘
  ↓
收集所有预测
  ↓
pred_matrix [n_samples, 6]
  ↓
Majority Voting
  ↓
ensemble_pred [n_samples]
```

### 评估流程
```
对每个子集 (Explicit/Implicit):
  ├─ 评估单个模型 → individual_metrics
  │   └─ 6个模型 × 4个指标 = 24个指标值
  │
  └─ 评估Ensemble → ensemble_metrics
      └─ 1个ensemble × 4个指标 = 4个指标值
  ↓
聚合结果
  ↓
输出CSV和Markdown
```

---

## 关键修复点

### 🔧 修复前的问题
```
❌ RandomForest: 使用 X (未标准化)
❌ GradientBoosting: 使用 X (未标准化)
   → 导致准确率只有 50.01%
```

### ✅ 修复后
```
✅ 所有模型: 使用 X_scaled (标准化)
   → RandomForest: 92.64% F1
   → GradientBoosting: 92.83% F1
```

---

## 逻辑验证检查点

### ✅ 特征一致性
- [x] 训练时：所有模型用 `X_train_scaled`
- [x] 预测时：所有模型用 `X_scaled`
- [x] **一致性保证** ✅

### ✅ 数据泄露防护
- [x] 使用独立测试集
- [x] Scaler 只用 `transform()` 不用 `fit()`
- [x] 没有使用训练数据

### ✅ 模型完整性
- [x] 所有6个模型都加载成功
- [x] 所有模型都参与评估
- [x] Ensemble 包含所有模型

### ✅ 结果合理性
- [x] 所有模型表现正常（~92-93% F1）
- [x] Explicit vs Implicit 结果合理
- [x] Ensemble 结果优于单个模型（合理）

---

## 执行验证

运行脚本后验证：
- [x] 所有模型成功加载
- [x] 特征正确标准化
- [x] 所有模型表现正常（无异常低准确率）
- [x] 结果文件正确生成
- [x] Markdown 报告包含完整信息

**所有检查点通过！** ✅

