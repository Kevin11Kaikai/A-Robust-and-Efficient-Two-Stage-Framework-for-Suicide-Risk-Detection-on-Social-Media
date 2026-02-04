# Task C: feature_importance_analysis.py 功能说明

## 问题确认

**问题**: `feature_importance_analysis.py` 是否起到"Using three tree-based models (RandomForest, XGBoost, GradientBoosting), we compute global feature importance, averaged across all models."的作用？

**答案**: ✅ **是的，完全正确！**

---

## 功能验证

### 1. 使用的模型（第58行）

```58:58:scripts_rebuttal/feature_importance_analysis.py
IMPORTANCE_MODELS = ["RandomForest", "XGBoost", "GradientBoosting"]
```

**确认**: ✅ 脚本只使用三个树模型

### 2. 全局特征重要性计算（第421行和448行）

```419:448:scripts_rebuttal/feature_importance_analysis.py
    for model_name, model in models.items():
        try:
            importance = model.feature_importances_  # 从每个模型提取
            
            # ...验证和归一化...
            
            all_importances.append({
                'model': model_name,
                'importances': importance
            })
    
    # Average importance across models
    avg_importance = np.mean([imp['importances'] for imp in all_importances], axis=0)
```

**确认**: ✅ 
- 从每个模型的 `feature_importances_` 属性提取
- 使用 `np.mean(axis=0)` 在所有模型间平均

### 3. 默认模式（全局分析）

```749:756:scripts_rebuttal/feature_importance_analysis.py
    else:
        # Original global analysis
        print("\n[Step 4] Extracting feature importance (global)...")
        importance_df = extract_feature_importance(
            trained_models,
            FEATURE_COLUMNS,
            normalize=args.normalize
        )
```

**确认**: ✅ 默认模式（不使用 `--by-category`）执行全局分析

---

## 两种模式对比

### 模式1: 全局分析（默认，符合你的描述）

**命令**:
```bash
python scripts_rebuttal/feature_importance_analysis.py
```

**功能**:
1. ✅ 加载三个树模型（RandomForest, XGBoost, GradientBoosting）
2. ✅ 从每个模型提取 `feature_importances_`
3. ✅ 在所有模型间平均重要性
4. ✅ 生成全局特征重要性排名

**输出**:
- `feature_importance_results.csv`: 全局特征重要性（所有数据）
- `feature_importance_plot.png`: 可视化图表
- `feature_importance_analysis.md`: Markdown报告

**这个方法的特点**:
- 基于模型训练时的全局特征重要性
- 反映了模型在整个训练集上的学习模式
- 不依赖具体的数据子集

---

### 模式2: 按类别分析（新增功能）

**命令**:
```bash
python scripts_rebuttal/feature_importance_analysis.py --by-category
```

**功能**:
1. ✅ 将数据分割为三个类别（explicit_suicide, explicit_non_suicide, implicit_suicide）
2. ✅ 对每个类别使用 permutation importance（基于数据子集）
3. ✅ 同样在所有模型间平均
4. ✅ 生成每个类别的特征重要性

**输出**:
- `feature_importance_explicit_suicide.csv`
- `feature_importance_explicit_non_suicide.csv`
- `feature_importance_implicit_suicide.csv`
- `feature_importance_by_category.csv`: 合并结果

**这个方法的特点**:
- 基于实际数据子集的permutation importance
- 可以在不同类别间公平比较
- 反映特征在不同类别数据上的实际重要性

---

## 核心代码逻辑（全局分析模式）

### Step 1: 模型选择
```python
IMPORTANCE_MODELS = ["RandomForest", "XGBoost", "GradientBoosting"]
```
只加载支持 `feature_importances_` 的树模型。

### Step 2: 提取特征重要性
```python
for model_name, model in models.items():
    importance = model.feature_importances_  # numpy数组，长度=9（特征数量）
    all_importances.append(importance)
```

### Step 3: 跨模型平均
```python
avg_importance = np.mean([imp['importances'] for imp in all_importances], axis=0)
```
- `axis=0`: 沿着模型维度平均
- 结果: 一个长度为9的数组，每个元素是所有模型对该特征重要性的平均值

### Step 4: 排序和排名
```python
importance_df = importance_df.sort_values('importance', ascending=False)
importance_df.insert(0, 'rank', range(1, len(importance_df) + 1))
```

---

## 结果示例

从 `feature_importance_results.csv` 可以看到：

| rank | feature | importance |
|------|---------|------------|
| 1 | feature_emotional_distress_high | 0.616463 |
| 2 | feature_suicide_intent | 0.249210 |
| 3 | feature_emotional_distress_low | 0.056105 |
| ... | ... | ... |

这些值是三个模型（RandomForest, XGBoost, GradientBoosting）的特征重要性的**平均值**。

---

## 总结

✅ **是的，`feature_importance_analysis.py` 确实起到了你描述的作用**:

1. ✅ 使用三个树模型：RandomForest, XGBoost, GradientBoosting
2. ✅ 计算全局特征重要性：从每个模型的 `feature_importances_` 提取
3. ✅ 在所有模型中平均：使用 `np.mean(axis=0)` 计算平均值

**额外功能**:
- 还支持按类别分析（使用 `--by-category` 参数）
- 这是新增功能，不影响默认的全局分析

**默认行为**（符合你的描述）:
```bash
python scripts_rebuttal/feature_importance_analysis.py
```
→ 计算全局特征重要性，在所有模型中平均 ✅


