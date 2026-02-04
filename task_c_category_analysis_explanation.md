# Task C: 按类别分析特征重要性 - 功能说明

## 新增功能

我已经添加了按类别分析特征重要性的功能，使用 **permutation importance** 方法，可以在不同数据子集上公平地评估特征重要性。

## 类别定义

脚本会将数据分割为三个类别：

1. **explicit_suicide**: 
   - `source == 'Suicide_Detection'` AND `true_label == 1`
   - 来自 Reddit 的明确自杀倾向样本

2. **explicit_non_suicide**: 
   - `source == 'Suicide_Detection'` AND `true_label == 0`
   - 来自 Reddit 的非自杀样本

3. **implicit_suicide**: 
   - `source == 'implicit_suicide'` AND `true_label == 1`
   - 来自 DeepSuiMind 的隐式自杀样本（没有 non-suicide）

## 使用方法

### 模式1：全局分析（原有功能，默认）

```bash
python scripts_rebuttal/feature_importance_analysis.py
```

从预训练模型中直接提取特征重要性（全局分析）

### 模式2：按类别分析（新增功能）

```bash
python scripts_rebuttal/feature_importance_analysis.py --by-category
```

使用 permutation importance 方法，分别计算每个类别的特征重要性

### 可选参数

```bash
# 归一化特征重要性（使总和为1）
python scripts_rebuttal/feature_importance_analysis.py --by-category --normalize

# 指定输出目录
python scripts_rebuttal/feature_importance_analysis.py --by-category --output-dir results_rebuttal
```

## 技术实现

### Permutation Importance 方法

**为什么使用 permutation importance？**

1. **公平性**: 可以在不同数据子集上使用同一个预训练模型，不需要重新训练
2. **基于数据**: 直接衡量特征对模型预测的实际贡献
3. **可解释性**: 通过打乱特征值来评估重要性，更直观

**工作原理**:

对于每个特征：
1. 保存原始预测准确率（baseline）
2. 随机打乱该特征的值
3. 重新预测，计算新的准确率
4. 重要性 = baseline准确率 - 打乱后的准确率
5. 重复多次（默认10次），取平均值

**优点**:
- 不依赖于模型内部结构
- 适用于任何模型类型
- 反映了特征在特定数据子集上的实际重要性

### 代码流程

```
加载数据 → 按类别分割 → 对每个类别:
  1. 准备特征和标签
  2. 标准化特征（使用训练时的scaler）
  3. 对每个模型计算permutation importance
  4. 跨模型平均
  5. 排序和排名
  → 输出每个类别的结果
```

## 输出文件

按类别分析模式会生成以下文件：

1. **feature_importance_explicit_suicide.csv**: Explicit suicide 类别的特征重要性
2. **feature_importance_explicit_non_suicide.csv**: Explicit non-suicide 类别的特征重要性
3. **feature_importance_implicit_suicide.csv**: Implicit suicide 类别的特征重要性
4. **feature_importance_by_category.csv**: 合并所有类别的结果

每个CSV文件包含：
- `rank`: 排名（1-9）
- `feature`: 特征名称
- `importance`: 重要性分数（permutation importance值）

## 关键修改

### 新增函数

1. **`split_data_by_category()`** (第235行)
   - 将数据分割为三个类别
   
2. **`compute_permutation_importance()`** (第262行)
   - 计算permutation importance
   
3. **`extract_feature_importance_by_category()`** (第305行)
   - 对每个类别提取特征重要性

4. **`load_models_and_scaler()`** (第141行)
   - 加载模型和scaler（按类别分析需要scaler来标准化特征）

### 修改的函数

1. **`verify_required_columns()`** (第101行)
   - 添加 `need_labels` 参数，按类别分析时需要 `source` 和 `true_label` 列

2. **`main()`** (第647行)
   - 添加 `--by-category` 参数
   - 支持两种分析模式

## 优势

### 相比全局分析

1. **更公平**: 每个类别单独分析，避免了类别不平衡的影响
2. **更有洞察力**: 可以发现不同类别中特征重要性的差异
3. **更准确**: 基于实际数据计算，而不是模型内部权重

### 相比重新训练

1. **更快**: 不需要重新训练模型
2. **更一致**: 使用同一个预训练模型，保证比较的公平性
3. **更稳定**: 不受训练随机性的影响

## 预期结果

按类别分析可能会发现：

1. **Explicit suicide**: 可能更依赖直接的自杀意图信号
2. **Explicit non-suicide**: 可能依赖不同的负面情感信号（不是自杀相关的）
3. **Implicit suicide**: 可能更依赖隐式信号（隐喻、情感困扰等）

这些差异可以用于：
- 理解模型在不同场景下的行为
- 改进特征提取策略
- 为ICLR rebuttal提供更详细的分析

## 注意事项

1. **数据要求**: 按类别分析需要数据包含 `source` 和 `true_label` 列
2. **计算时间**: Permutation importance需要更多计算时间（每个特征重复10次预测）
3. **样本数量**: 确保每个类别有足够的样本（建议至少100个样本）

## 下一步

运行按类别分析后，可以：
1. 比较三个类别中特征重要性的差异
2. 识别哪些特征对不同类别更重要
3. 在ICLR rebuttal中讨论这些发现


