# Task B: evaluate_on_subset 函数工作原理详解

## 核心概念

**重要**: `evaluate_on_subset` 函数本身**并不负责分割数据**，它只是一个通用的评估函数，接受**已经分割好的数据子集**作为参数。

实际的数据分割工作是在 `main()` 函数中完成的，然后分别调用 `evaluate_on_subset` 两次（一次用于 explicit，一次用于 implicit）。

---

## 完整数据流

### Step 1: 数据分割（在 main() 函数中）

```python
# main() 函数中的第521-529行

# 创建布尔掩码（mask）
explicit_mask = df_test['source'] == 'Suicide_Detection'  # 筛选 explicit 数据
implicit_mask = df_test['source'] == 'implicit_suicide'   # 筛选 implicit 数据

# 使用掩码分割数据
X_explicit = X[explicit_mask]                # 提取 explicit 特征（未标准化）
X_explicit_scaled = X_scaled[explicit_mask]  # 提取 explicit 特征（标准化）
y_explicit = y[explicit_mask]                # 提取 explicit 标签

X_implicit = X[implicit_mask]                # 提取 implicit 特征（未标准化）
X_implicit_scaled = X_scaled[implicit_mask]  # 提取 implicit 特征（标准化）
y_implicit = y[implicit_mask]                # 提取 implicit 标签
```

**关键点**:
- 使用 pandas 布尔索引 (`mask`) 筛选数据
- `explicit_mask` 是一个布尔数组，标记哪些行的 `source == 'Suicide_Detection'`
- `X[explicit_mask]` 只返回满足条件的行

---

### Step 2: 第一次调用 evaluate_on_subset（Explicit 子集）

```python
# main() 函数中的第547-554行

explicit_ensemble_metrics, explicit_individual_metrics = evaluate_on_subset(
    trained_models,      # 预训练的模型字典
    X_explicit,          # 已经分割好的 explicit 特征（未标准化）
    X_explicit_scaled,   # 已经分割好的 explicit 特征（标准化）
    y_explicit,          # 已经分割好的 explicit 标签
    scaler,              # Scaler 对象
    "explicit"           # 子集名称（用于日志输出）
)
```

**传入的参数**:
- `X_explicit`: 只包含 `source == 'Suicide_Detection'` 的样本的特征
- `X_explicit_scaled`: 只包含 explicit 样本的标准化特征
- `y_explicit`: 只包含 explicit 样本的标签

---

### Step 3: 第二次调用 evaluate_on_subset（Implicit 子集）

```python
# main() 函数中的第578-585行

implicit_ensemble_metrics, implicit_individual_metrics = evaluate_on_subset(
    trained_models,      # 同样的模型（复用）
    X_implicit,          # 已经分割好的 implicit 特征（未标准化）
    X_implicit_scaled,   # 已经分割好的 implicit 特征（标准化）
    y_implicit,          # 已经分割好的 implicit 标签
    scaler,              # Scaler 对象（复用）
    "implicit"           # 子集名称（用于日志输出）
)
```

**传入的参数**:
- `X_implicit`: 只包含 `source == 'implicit_suicide'` 的样本的特征
- `X_implicit_scaled`: 只包含 implicit 样本的标准化特征
- `y_implicit`: 只包含 implicit 样本的标签

---

## evaluate_on_subset 函数内部逻辑

```python
def evaluate_on_subset(
    models: Dict,
    X: np.ndarray,          # 接收已经分割好的特征（未标准化）
    X_scaled: np.ndarray,   # 接收已经分割好的特征（标准化）
    y: np.ndarray,          # 接收已经分割好的标签
    scaler: object,
    subset_name: str        # 子集名称，用于日志输出
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
```

### 函数执行步骤：

#### 1. 评估所有单个模型（第318行）
```python
individual_metrics = evaluate_all_models(models, X, X_scaled, y, subset_name)
```
- 对传入的**已分割数据**评估每个模型
- 返回每个模型的指标字典

#### 2. 计算 Ensemble 预测（第322行）
```python
y_pred = get_ensemble_predictions(models, X, X_scaled, scaler)
```
- 使用**已分割的特征**进行 ensemble 预测
- 所有模型对同一批数据（explicit 或 implicit）进行预测

#### 3. 计算 Ensemble 指标（第325行）
```python
ensemble_metrics = compute_metrics(y, y_pred)
```
- 使用**已分割的真实标签**和预测结果计算指标
- 这里的 `y` 已经是分割后的子集标签

---

## 完整流程可视化

```
完整测试集 (24,805 样本)
    ↓
    ├─ 按 source 列分割
    │
    ├─ Explicit 子集 (23,200 样本)
    │   └─ 条件: source == 'Suicide_Detection'
    │       ↓
    │   └─ 调用 evaluate_on_subset(
    │           models, X_explicit, X_explicit_scaled, y_explicit, scaler, "explicit"
    │       )
    │       ↓
    │   └─ 返回: explicit_ensemble_metrics, explicit_individual_metrics
    │
    └─ Implicit 子集 (1,605 样本)
        └─ 条件: source == 'implicit_suicide'
            ↓
        └─ 调用 evaluate_on_subset(
                models, X_implicit, X_implicit_scaled, y_implicit, scaler, "implicit"
            )
            ↓
        └─ 返回: implicit_ensemble_metrics, implicit_individual_metrics
```

---

## 关键理解点

### 1. 函数职责分离

**`evaluate_on_subset` 的职责**:
- ✅ 对给定的数据子集进行评估
- ✅ 评估所有单个模型
- ✅ 计算 ensemble 预测和指标
- ❌ **不负责数据分割**（数据分割在 main() 中完成）

**`main()` 函数的职责**:
- ✅ 加载完整测试集
- ✅ 按 source 列分割数据
- ✅ 调用 `evaluate_on_subset` 两次（分别传入不同的子集）

### 2. 数据分割发生在函数外部

数据分割发生在第521-529行，**在调用 `evaluate_on_subset` 之前**：

```python
# 第521-529行：数据分割
explicit_mask = df_test['source'] == 'Suicide_Detection'
implicit_mask = df_test['source'] == 'implicit_suicide'

X_explicit = X[explicit_mask]      # 分割
X_implicit = X[implicit_mask]      # 分割

# 第547行：第一次调用（传入 explicit 数据）
evaluate_on_subset(..., X_explicit, ..., y_explicit, ...)

# 第578行：第二次调用（传入 implicit 数据）
evaluate_on_subset(..., X_implicit, ..., y_implicit, ...)
```

### 3. 为什么这样设计？

**优点**:
1. **函数复用**: `evaluate_on_subset` 是一个通用函数，可以对任何数据子集评估
2. **职责清晰**: 数据分割和评估逻辑分离，代码更清晰
3. **灵活性**: 可以轻松评估其他子集（如按 stage、按其他条件等）

---

## 实际执行示例

### Explicit 子集评估流程：

```
evaluate_on_subset() 被调用
    ↓
接收参数: X_explicit (23,200 × 9), y_explicit (23,200)
    ↓
1. evaluate_all_models():
    - RandomForest.predict(X_explicit_scaled) → y_pred_rf
    - LinearSVC.predict(X_explicit_scaled) → y_pred_svc
    - ... (其他模型)
    - 计算每个模型的指标
    ↓
2. get_ensemble_predictions():
    - 收集所有模型的预测
    - Majority voting → y_pred_ensemble
    ↓
3. compute_metrics(y_explicit, y_pred_ensemble):
    - Accuracy, Precision, Recall, F1
    ↓
返回: (ensemble_metrics, individual_metrics)
```

### Implicit 子集评估流程：

```
evaluate_on_subset() 被调用（第二次）
    ↓
接收参数: X_implicit (1,605 × 9), y_implicit (1,605)
    ↓
同样的流程，但是：
    - 数据规模不同（1,605 vs 23,200）
    - 特征分布可能不同
    - 标签分布可能不同
    ↓
返回: (ensemble_metrics, individual_metrics)
```

---

## 代码位置总结

| 步骤 | 代码位置 | 说明 |
|------|----------|------|
| 数据分割 | `main()` 第521-529行 | 创建掩码并分割数据 |
| Explicit 评估 | `main()` 第547行 | 第一次调用 `evaluate_on_subset` |
| Implicit 评估 | `main()` 第578行 | 第二次调用 `evaluate_on_subset` |
| 评估逻辑 | `evaluate_on_subset()` 第295-335行 | 通用评估函数 |

---

## 总结

**`evaluate_on_subset` 函数如何分别在 explicit 和 implicit 数据集上评估？**

1. **不是函数内部做的分割**，而是在 `main()` 函数中先分割数据
2. **函数被调用了两次**：
   - 第一次传入 explicit 子集（23,200样本）
   - 第二次传入 implicit 子集（1,605样本）
3. **每次调用都独立评估**，函数内部逻辑完全相同，只是输入数据不同
4. **结果是分开返回的**，在 `main()` 中分别收集和保存

这是一种**函数式编程**的设计模式：函数本身是无状态的，接受输入并返回输出，数据的分割和组合在调用方（`main()`）完成。


