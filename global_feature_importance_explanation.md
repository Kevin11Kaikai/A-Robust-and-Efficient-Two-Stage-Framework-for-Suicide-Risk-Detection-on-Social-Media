# Global Feature Importance 概念详解

## 什么是 Global Feature Importance？

**Global Feature Importance（全局特征重要性）** 是指：**模型在整个训练数据集上学到的特征重要性，反映的是特征对整个模型的总体贡献**。

---

## 核心特点

### 1. "Global" 的含义

- **Global = 全局的、整体的**
- 重要性分数是基于**整个训练数据集**计算的
- 不考虑特定的数据子集或条件
- 反映的是特征对模型整体的平均贡献

### 2. 与模型训练的关系

Global feature importance 是**模型训练过程的副产品**：

```
训练过程:
  1. 模型在完整训练集上学习
  2. 树模型（如RandomForest）在构建树时记录：
     - 哪个特征被用来分割节点
     - 使用该特征分割后信息增益/基尼不纯度的减少
     - 该特征在多少节点中被使用
  3. 最终计算出每个特征的重要性分数
```

---

## 在 Task C 中的实现

### 代码位置

```58:58:scripts_rebuttal/feature_importance_analysis.py
IMPORTANCE_MODELS = ["RandomForest", "XGBoost", "GradientBoosting"]
```

```421:448:scripts_rebuttal/feature_importance_analysis.py
            importance = model.feature_importances_  # 从模型提取全局重要性
            # ...
    # Average importance across models
    avg_importance = np.mean([imp['importances'] for imp in all_importances], axis=0)
```

### 执行流程

```
预训练模型（已在完整训练集上训练）
    ↓
从模型的 feature_importances_ 属性提取
    ↓
这是模型在训练时计算好的全局重要性
    ↓
对三个模型的重要性求平均
    ↓
得到最终的全局特征重要性
```

---

## 具体计算方式（以RandomForest为例）

### RandomForest 的 Global Feature Importance

RandomForest 计算特征重要性的方法：

1. **对于每棵树**：
   - 记录每个特征被用来分割节点的次数
   - 记录每次分割带来的信息增益（或基尼不纯度减少）
   - 重要性 = 使用次数 × 平均信息增益

2. **对所有树求平均**：
   ```
   特征i的重要性 = (所有树中特征i的重要性总和) / (树的数量)
   ```

3. **归一化**（可选）：
   ```
   归一化后重要性 = 原始重要性 / (所有特征重要性之和)
   ```

### 示例

假设我们有一个简单的RandomForest：

```
树1:
  根节点: 用 feature_emotional_distress_high 分割 → 信息增益 = 0.5
  左子节点: 用 feature_suicide_intent 分割 → 信息增益 = 0.3
  
树2:
  根节点: 用 feature_emotional_distress_high 分割 → 信息增益 = 0.6
  右子节点: 用 feature_emotional_distress_high 分割 → 信息增益 = 0.2
```

**特征重要性计算**：
- `feature_emotional_distress_high`: (0.5 + 0.6 + 0.2) / 2 = 0.65
- `feature_suicide_intent`: 0.3 / 2 = 0.15

---

## Global vs Local Feature Importance

### Global Feature Importance（全局）

**特点**：
- ✅ 反映特征在**整个数据集**上的重要性
- ✅ 基于模型训练时的学习
- ✅ 一个模型只有**一个**全局重要性向量
- ✅ 不需要新的数据来计算

**例子**（Task C默认模式）：
```python
# 从预训练模型中直接提取
importance = model.feature_importances_  # 这是全局的
```

**结果**：
```
feature_emotional_distress_high: 0.616  ← 在整个训练集上的重要性
feature_suicide_intent: 0.249
...
```

---

### Local/Conditional Feature Importance（局部/条件）

**特点**：
- ✅ 反映特征在**特定数据子集**上的重要性
- ✅ 基于实际数据计算（如permutation importance）
- ✅ 同一个模型可以有**多个**局部重要性（不同子集不同）
- ✅ 需要新的数据来计算

**例子**（Task C的 --by-category 模式）：
```python
# 使用permutation importance在特定子集上计算
importance = compute_permutation_importance(model, X_subset, y_subset)
```

**结果**：
```
Explicit Suicide子集:
  feature_emotional_distress_high: 0.xxx  ← 只在这个子集上的重要性
  ...

Implicit Suicide子集:
  feature_emotional_distress_high: 0.yyy  ← 只在这个子集上的重要性
  ...
```

---

## Global Feature Importance 的优点和局限性

### ✅ 优点

1. **计算简单**：
   - 直接从模型属性提取，无需额外计算
   - 不需要新的数据

2. **快速**：
   - 是模型训练时的副产品，已经计算好了

3. **稳定**：
   - 基于完整训练集，不受特定样本影响

4. **可解释性**：
   - 反映模型整体的学习模式
   - 可以看出模型"认为"哪些特征最重要

---

### ⚠️ 局限性

1. **不能反映子集差异**：
   - 无法知道在explicit vs implicit数据上的差异
   - 无法知道在suicide vs non-suicide上的差异

2. **可能受类别不平衡影响**：
   - 如果训练集中某些类别占主导，重要性可能偏向这些类别

3. **是"平均"的重要性**：
   - 反映的是所有数据上的平均重要性
   - 可能掩盖特定子集的差异

---

## Task C 中的两种方法对比

### 方法1: Global Feature Importance（默认）

```bash
python scripts_rebuttal/feature_importance_analysis.py
```

**使用场景**：
- 想了解模型整体认为哪些特征最重要
- 需要快速得到特征重要性排名
- 用于一般性的模型解释

**结果示例**：
```
rank | feature | importance
1    | emotional_distress_high | 0.616  ← 全局平均重要性
2    | suicide_intent | 0.249
```

**含义**：
- "在所有训练数据上，模型认为emotional_distress_high是最重要的特征"
- 这个结论适用于**整个数据集**的平均情况

---

### 方法2: Category-specific Feature Importance（--by-category）

```bash
python scripts_rebuttal/feature_importance_analysis.py --by-category
```

**使用场景**：
- 想了解不同类别（explicit suicide, explicit non-suicide, implicit）中特征的差异
- 需要公平比较不同数据子集
- 用于深入分析

**结果示例**：
```
Explicit Suicide:
  1 | emotional_distress_high | 0.xxx  ← 只在explicit suicide子集上的重要性

Implicit Suicide:
  1 | is_metaphor | 0.yyy  ← 只在implicit suicide子集上的重要性
```

**含义**：
- "在explicit suicide数据上，模型认为emotional_distress_high最重要"
- "在implicit suicide数据上，模型认为is_metaphor最重要"
- 可以看到**不同子集之间的差异**

---

## 实际例子说明

### 场景：理解"Global"的含义

假设我们有1000个样本的训练集：
- 500个 explicit suicide
- 400个 explicit non-suicide  
- 100个 implicit suicide

**Global Feature Importance**：
- 从这**全部1000个样本**上学到的特征重要性
- 反映的是所有样本的平均重要性
- 例如：`feature_suicide_intent` 的重要性 = 0.25

**这个0.25的含义**：
- 不是"只在explicit suicide中的重要性"
- 也不是"只在implicit中的重要性"
- 而是"在整个1000个样本上的平均重要性"

---

### 为什么需要Category-specific分析？

因为Global重要性可能掩盖差异：

**Global重要性显示**：
```
feature_suicide_intent: 0.25  ← 平均重要性
```

但实际可能是：
- 在 explicit suicide 子集中：0.88（非常重要！）
- 在 explicit non-suicide 子集中：0.03（不重要）
- 在 implicit suicide 子集中：0.89（非常重要！）

**平均后** = 0.25，但掩盖了在特定子集上的真实重要性！

---

## 总结

### Global Feature Importance

| 特征 | 说明 |
|------|------|
| **定义** | 基于整个训练数据集的特征重要性 |
| **来源** | 模型训练时的副产品（`model.feature_importances_`） |
| **计算** | 无需额外计算，直接从模型属性提取 |
| **适用范围** | 整个数据集 |
| **优点** | 简单、快速、稳定 |
| **缺点** | 无法反映子集差异，可能掩盖局部特征 |

### 在你的Task C中

**默认模式（Global）**：
- 提取三个树模型的全局重要性
- 跨模型平均
- 得到**整体的**特征重要性排名

**--by-category模式（Category-specific）**：
- 使用permutation importance
- 在每个类别子集上分别计算
- 得到**类别特定的**特征重要性

两种方法都有价值，取决于你的分析目标！


