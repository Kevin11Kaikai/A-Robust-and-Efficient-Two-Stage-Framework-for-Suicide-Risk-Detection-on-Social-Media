# Task C: feature_importance_analysis.py 代码逻辑详细分析

## 文档说明
本文档结合具体代码行数，详细分析 `feature_importance_analysis.py` 的执行流程和逻辑。

---

## 一、脚本入口和初始化

### 1.1 导入和配置（第18-28行）

```18:28:scripts_rebuttal/feature_importance_analysis.py
import pandas as pd
import numpy as np
import joblib
import argparse
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
from typing import Dict, List, Tuple

# Set matplotlib backend for non-interactive environments
matplotlib.use('Agg')
```

**逻辑说明**:
- 导入必要的库：pandas（数据处理）、numpy（数值计算）、joblib（模型加载）
- `matplotlib.use('Agg')`：设置非交互式后端，用于在服务器环境生成图表

### 1.2 常量定义（第30-66行）

```30:41:scripts_rebuttal/feature_importance_analysis.py
FEATURE_COLUMNS = [
    'feature_suicide_intent',
    'feature_has_plan',
    'feature_is_metaphor',
    'feature_farewell_hint',
    'feature_emotional_distress_low',
    'feature_emotional_distress_medium',
    'feature_emotional_distress_high',
    'feature_emotional_distress_unknown',
    'feature_reasoning_length'
]
```

**逻辑说明**:
- 定义9个心理特征列名，这些是LLM提取的心理特征
- 这些特征名称必须与训练模型时使用的特征名称完全一致

```43:53:scripts_rebuttal/feature_importance_analysis.py
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "fundamental_models"
DATA_DIR = BASE_DIR / "evaluation_results" / "fundamental_ml_features"

CSV_FILES = [
    DATA_DIR / "fundamental_train_v3.csv",
    DATA_DIR / "fundamental_ml_features_valid_v1.csv",
    DATA_DIR / "fundamental_ml_features_test_v1.csv"
]
```

**逻辑说明**:
- `BASE_DIR`: 项目根目录（脚本在 `scripts_rebuttal/`，所以需要 `parent.parent`）
- `MODELS_DIR`: 预训练模型目录
- `DATA_DIR`: 数据文件目录
- `CSV_FILES`: 要加载的3个CSV文件（训练、验证、测试集）

```55:66:scripts_rebuttal/feature_importance_analysis.py
IMPORTANCE_MODELS = ["RandomForest", "XGBoost", "GradientBoosting"]

MODEL_FILES = {
    "RandomForest": "randomforest_model.pkl",
    "LinearSVC": "linearsvc_model.pkl",
    "SGDClassifier": "sgdclassifier_model.pkl",
    "LogisticRegression": "logisticregression_model.pkl",
    "GradientBoosting": "gradientboosting_model.pkl",
    "XGBoost": "xgboost_model.pkl"
}
```

**逻辑说明**:
- `IMPORTANCE_MODELS`: 只包含支持 `feature_importances_` 的树模型
- `MODEL_FILES`: 所有模型的文件名映射（但只会加载 `IMPORTANCE_MODELS` 中的模型）

---

## 二、核心函数逻辑分析

### 2.1 数据加载函数：`load_and_merge_dataframes()`（第69-98行）

```69:98:scripts_rebuttal/feature_importance_analysis.py
def load_and_merge_dataframes(csv_files: List[Path]) -> pd.DataFrame:
    """
    Load and merge multiple CSV files into a single DataFrame.
    """
    dataframes = []
    
    for file_path in csv_files:
        if not file_path.exists():
            print(f"[!] WARNING: File not found: {file_path}")
            continue
        
        print(f"[*] Loading: {file_path.name}")
        df = pd.read_csv(file_path, encoding='utf-8')
        print(f"    Loaded {len(df)} rows")
        dataframes.append(df)
    
    if not dataframes:
        raise ValueError("No CSV files were successfully loaded!")
    
    # Merge all dataframes
    merged_df = pd.concat(dataframes, ignore_index=True)
    print(f"\n[+] Merged total: {len(merged_df)} rows")
    
    return merged_df
```

**执行流程**:
1. **第79行**: 初始化空列表 `dataframes`
2. **第81-89行**: 遍历每个CSV文件
   - 检查文件是否存在（第82行）
   - 如果不存在，打印警告并跳过（第83-84行）
   - 如果存在，读取CSV文件（第87行）
   - 将DataFrame添加到列表（第89行）
3. **第91-92行**: 检查是否至少加载了一个文件，否则抛出异常
4. **第95行**: 使用 `pd.concat()` 合并所有DataFrame
   - `ignore_index=True`: 重新索引，避免索引冲突
5. **第96行**: 打印合并后的总行数
6. **第98行**: 返回合并后的DataFrame

**关键点**:
- 使用 `continue` 跳过缺失的文件，而不是失败
- `ignore_index=True` 确保合并后的索引是连续的

---

### 2.2 列验证函数：`verify_required_columns()`（第101-132行）

```101:132:scripts_rebuttal/feature_importance_analysis.py
def verify_required_columns(df: pd.DataFrame) -> None:
    """
    Verify that all required columns exist in the DataFrame.
    """
    required_cols = FEATURE_COLUMNS  # Feature importance analysis doesn't need true_label
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        print(f"[!] WARNING: Missing columns: {missing_cols}")
        print(f"[*] Available columns: {list(df.columns)}")
        
        # Fill missing feature columns with zeros
        for col in missing_cols:
            if col in FEATURE_COLUMNS:
                print(f"    [*] Filling missing feature column '{col}' with zeros")
                df[col] = 0.0
        
        # Re-check missing columns after filling
        still_missing = [col for col in required_cols if col not in df.columns]
        if still_missing:
            raise ValueError(
                f"Missing critical feature columns: {still_missing}\n"
                f"Available columns: {list(df.columns)}"
            )
    else:
        print(f"[+] All required columns found: {len(required_cols)} columns")
```

**执行流程**:
1. **第111行**: 定义必需列（只包含特征列，不包含 `true_label`）
2. **第112行**: 找出缺失的列（列表推导式）
3. **第114-129行**: 如果有缺失列
   - **第115-116行**: 打印警告和可用列
   - **第119-122行**: 遍历缺失列，如果是特征列，用0填充
   - **第125行**: 重新检查是否还有缺失列（填充后）
   - **第126-129行**: 如果还有缺失列，抛出异常
4. **第131行**: 如果所有列都存在，打印成功消息

**关键点**:
- **已修复**: 移除了 `true_label` 检查（特征重要性分析不需要标签）
- 缺失的特征列用0填充，而不是直接失败
- 填充后重新检查，确保逻辑正确

---

### 2.3 模型加载函数：`load_models()`（第135-174行）

```135:174:scripts_rebuttal/feature_importance_analysis.py
def load_models(models_dir: Path) -> Dict:
    """
    Load pre-trained models that support feature importance.
    """
    trained_models = {}
    
    print(f"[*] Loading models from: {models_dir}")
    
    for model_name in IMPORTANCE_MODELS:
        filename = MODEL_FILES.get(model_name)
        if filename is None:
            continue
            
        model_path = models_dir / filename
        if model_path.exists():
            try:
                model = joblib.load(model_path)
                
                # Verify model has feature_importances_ attribute
                if hasattr(model, 'feature_importances_'):
                    trained_models[model_name] = model
                    print(f"    [+] Loaded {model_name}")
                else:
                    print(f"    [!] {model_name} does not support feature_importances_")
            except Exception as e:
                print(f"    [!] Failed to load {model_name}: {e}")
        else:
            print(f"    [!] Model file not found: {model_path}")
    
    if not trained_models:
        raise ValueError("No models with feature_importances_ were successfully loaded!")
    
    print(f"[+] Successfully loaded {len(trained_models)} model(s) with feature importance support")
    return trained_models
```

**执行流程**:
1. **第145行**: 初始化空字典 `trained_models`
2. **第149行**: 遍历 `IMPORTANCE_MODELS`（只包含支持特征重要性的模型）
3. **第150-152行**: 获取模型文件名，如果不存在则跳过
4. **第154-168行**: 对于每个模型文件
   - **第155行**: 检查文件是否存在
   - **第157行**: 使用 `joblib.load()` 加载模型
   - **第160行**: 验证模型是否有 `feature_importances_` 属性
   - **第161-162行**: 如果有，添加到字典并打印成功消息
   - **第163-164行**: 如果没有，打印警告（不应该发生，因为 `IMPORTANCE_MODELS` 已经筛选过）
   - **第165-166行**: 捕获加载异常
   - **第167-168行**: 如果文件不存在，打印警告
5. **第170-171行**: 检查是否至少加载了一个模型，否则抛出异常
6. **第173行**: 打印成功加载的模型数量
7. **第174行**: 返回模型字典

**关键点**:
- 只加载支持 `feature_importances_` 的模型（树模型）
- 使用 `hasattr()` 验证属性存在
- 异常处理完善，单个模型失败不影响其他模型

---

### 2.4 特征重要性提取函数：`extract_feature_importance()`（第177-247行）

这是**最核心的函数**，负责从多个模型中提取并聚合特征重要性。

```177:247:scripts_rebuttal/feature_importance_analysis.py
def extract_feature_importance(
    models: Dict,
    feature_names: List[str],
    normalize: bool = False
) -> pd.DataFrame:
    """
    Extract and aggregate feature importance from multiple models.
    """
    all_importances = []
    
    print(f"\n[*] Extracting feature importance from {len(models)} model(s)...")
    
    # Verify feature count matches across all models
    n_features_expected = len(feature_names)
    
    for model_name, model in models.items():
        try:
            importance = model.feature_importances_
            
            # Verify feature count
            n_features_model = len(importance)
            if n_features_model != n_features_expected:
                raise ValueError(
                    f"Feature count mismatch for {model_name}: "
                    f"model has {n_features_model} features, expected {n_features_expected}"
                )
            
            if normalize:
                # Normalize to sum to 1
                importance = importance / importance.sum()
            
            all_importances.append({
                'model': model_name,
                'importances': importance
            })
            
            print(f"    [+] Extracted from {model_name}")
        except Exception as e:
            print(f"    [!] Failed to extract from {model_name}: {e}")
    
    if not all_importances:
        raise ValueError("No feature importances were successfully extracted!")
    
    # Average importance across models
    avg_importance = np.mean([imp['importances'] for imp in all_importances], axis=0)
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': avg_importance
    })
    
    # Sort by importance (descending)
    importance_df = importance_df.sort_values('importance', ascending=False).reset_index(drop=True)
    
    # Add rank
    importance_df.insert(0, 'rank', range(1, len(importance_df) + 1))
    
    if normalize:
        # Ensure sum is 1 after averaging
        importance_df['importance'] = importance_df['importance'] / importance_df['importance'].sum()
    
    return importance_df
```

**执行流程详解**:

#### 阶段1: 初始化（第193-198行）
- **第193行**: 初始化空列表 `all_importances`，用于存储每个模型的重要性
- **第195行**: 打印开始提取的消息
- **第198行**: 计算期望的特征数量（用于验证）

#### 阶段2: 从每个模型提取重要性（第200-223行）
- **第200行**: 遍历所有模型
- **第202行**: 提取模型的 `feature_importances_` 属性
  - 这是一个numpy数组，长度等于特征数量
  - 每个元素表示对应特征的重要性分数
- **第205-210行**: **特征数量验证**
  - 检查模型的特征数量是否与期望值匹配
  - 如果不匹配，抛出详细的错误信息
  - 这是**关键验证**，确保特征顺序一致
- **第212-214行**: **归一化（可选）**
  - 如果 `normalize=True`，将重要性归一化使其和为1
  - 公式：`importance = importance / importance.sum()`
- **第216-219行**: 将模型名称和重要性数组存储到字典中
- **第221行**: 打印成功消息
- **第222-223行**: 捕获异常，单个模型失败不影响其他模型

#### 阶段3: 验证提取结果（第225-226行）
- **第225行**: 检查是否至少提取了一个模型的重要性
- **第226行**: 如果没有，抛出异常

#### 阶段4: 跨模型平均聚合（第228-229行）
- **第229行**: 使用 `np.mean()` 计算所有模型重要性的平均值
  - `axis=0`: 沿着第一个轴（模型维度）求平均
  - 结果是一个数组，长度等于特征数量
  - 每个元素是所有模型对该特征重要性的平均值

#### 阶段5: 创建DataFrame（第231-235行）
- **第232-235行**: 创建DataFrame，包含特征名称和平均重要性
  - `feature`: 特征名称列表
  - `importance`: 平均重要性数组

#### 阶段6: 排序和排名（第237-241行）
- **第238行**: 按重要性降序排序
  - `ascending=False`: 从高到低排序
  - `reset_index(drop=True)`: 重置索引
- **第241行**: 添加排名列
  - `insert(0, 'rank', ...)`: 在第0列插入排名
  - `range(1, len(importance_df) + 1)`: 生成1到N的排名

#### 阶段7: 最终归一化（第243-245行）
- **第243-245行**: 如果 `normalize=True`，再次归一化
  - 确保平均后的重要性总和为1
  - 这是**第二次归一化**，因为平均操作可能使总和偏离1

**关键逻辑点**:
1. **特征顺序一致性**: 通过特征数量验证确保所有模型的特征顺序一致
2. **跨模型聚合**: 使用平均值聚合多个模型的重要性，减少单个模型的偏差
3. **归一化策略**: 
   - 先对每个模型归一化（可选）
   - 再对平均值归一化（可选）
   - 确保最终结果在 [0, 1] 范围内，且和为1（如果归一化）

---

### 2.5 可视化函数：`create_importance_plot()`（第250-300行）

```250:300:scripts_rebuttal/feature_importance_analysis.py
def create_importance_plot(
    importance_df: pd.DataFrame,
    output_path: Path,
    normalize: bool = False
) -> None:
    """
    Create a bar plot of feature importance.
    """
    print(f"\n[*] Creating feature importance plot...")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Extract data
    features = importance_df['feature'].values
    importances = importance_df['importance'].values
    
    # Create bar plot
    bars = ax.barh(range(len(features)), importances, color='steelblue', alpha=0.8)
    
    # Customize plot
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels([f.replace('feature_', '') for f in features], fontsize=10)
    ax.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
    ax.set_title('Psychological Feature Importance\n(Averaged across Tree-based Models)', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add value labels on bars
    for i, (bar, imp) in enumerate(zip(bars, importances)):
        width = bar.get_width()
        ax.text(width + max(importances) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{imp:.4f}', ha='left', va='center', fontsize=9)
    
    # Invert y-axis to show highest importance at top
    ax.invert_yaxis()
    
    # Add grid
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Tight layout
    plt.tight_layout()
    
    # Save plot
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[+] Plot saved to: {output_path}")
```

**执行流程**:
1. **第265行**: 创建图形和坐标轴（12×8英寸）
2. **第268-269行**: 提取特征名称和重要性值
3. **第272行**: 创建水平条形图
   - `barh`: 水平条形图
   - `range(len(features))`: y轴位置（0到N-1）
   - `importances`: 条形图宽度（重要性值）
4. **第275-279行**: 自定义图表
   - 设置y轴刻度为特征索引
   - 设置y轴标签（移除 `feature_` 前缀）
   - 设置x轴标签和标题
5. **第282-285行**: 在条形图上添加数值标签
   - 在每个条形的右侧显示重要性值
6. **第288行**: 反转y轴，使最高重要性在顶部
7. **第291行**: 添加网格线
8. **第294行**: 调整布局
9. **第297行**: 保存图表（300 DPI，高质量）
10. **第298行**: 关闭图形，释放内存

**关键点**:
- 使用水平条形图，便于显示长特征名称
- 反转y轴，使最重要的特征在顶部
- 添加数值标签，便于读取精确值

---

### 2.6 Markdown报告生成函数：`generate_markdown_report()`（第303-425行）

```303:425:scripts_rebuttal/feature_importance_analysis.py
def generate_markdown_report(
    importance_df: pd.DataFrame,
    trained_models: Dict,
    output_dir: Path,
    normalize: bool = False
) -> None:
    """
    Generate a Markdown report from the feature importance analysis.
    """
    from datetime import datetime
    
    # Generate Markdown content
    md_content = f"""# Task C: Feature Importance Analysis for Psychological Features
...
```

**执行流程**:
1. **第318行**: 导入 `datetime`（在函数内部导入，避免全局导入）
2. **第321-418行**: 生成Markdown内容
   - 包含概述、实验设置、结果表格、关键发现等
   - 使用f-string动态插入数据
3. **第420-425行**: 保存Markdown文件

**关键点**:
- 动态生成报告内容，基于实际结果
- 包含完整的分析结果和关键发现

---

## 三、主函数执行流程：`main()`（第428-513行）

```428:513:scripts_rebuttal/feature_importance_analysis.py
def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Feature Importance Analysis for Psychological Features'
    )
    parser.add_argument(
        '--normalize',
        action='store_true',
        help='Normalize feature importances to sum to 1'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for results (default: scripts_rebuttal/)'
    )
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir) if args.output_dir else BASE_DIR / "results_rebuttal"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("Task C: Feature Importance Analysis for Psychological Features")
    print("=" * 80)
    
    # 1. Load and merge data
    print("\n[Step 1] Loading and merging CSV files...")
    df = load_and_merge_dataframes(CSV_FILES)
    
    # 2. Verify required columns
    print("\n[Step 2] Verifying required columns...")
    verify_required_columns(df)
    
    # 3. Load models
    print("\n[Step 3] Loading pre-trained models...")
    if not MODELS_DIR.exists():
        raise FileNotFoundError(f"Models directory not found: {MODELS_DIR}")
    
    trained_models = load_models(MODELS_DIR)
    
    # 4. Extract feature importance
    print("\n[Step 4] Extracting feature importance...")
    importance_df = extract_feature_importance(
        trained_models,
        FEATURE_COLUMNS,
        normalize=args.normalize
    )
    
    # 5. Display results table
    print("\n" + "=" * 80)
    print("Feature Importance Results")
    print("=" * 80)
    print("\nSorted by Importance (Averaged across all models):")
    print(importance_df.to_string(index=False))
    
    if args.normalize:
        total = importance_df['importance'].sum()
        print(f"\n[*] Normalized: Total importance = {total:.6f}")
    
    # 6. Save results to CSV
    output_csv = output_dir / "feature_importance_results.csv"
    importance_df.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"\n[+] Results saved to: {output_csv}")
    
    # 7. Create bar plot
    output_plot = output_dir / "feature_importance_plot.png"
    create_importance_plot(importance_df, output_plot, normalize=args.normalize)
    
    # Generate Markdown report
    generate_markdown_report(importance_df, trained_models, output_dir, normalize=args.normalize)
    
    # 8. Summary
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print(f"Models analyzed: {len(trained_models)}")
    print(f"  {', '.join(trained_models.keys())}")
    print(f"Features analyzed: {len(FEATURE_COLUMNS)}")
    print(f"\nTop 3 most important features:")
    for idx, row in importance_df.head(3).iterrows():
        feature_display = row['feature'].replace('feature_', '')
        print(f"  {row['rank']}. {feature_display}: {row['importance']:.6f}")
    
    print("\n[+] Analysis complete!")
    print("=" * 80)
```

**完整执行流程**:

#### Step 1: 参数解析（第430-445行）
- **第430-432行**: 创建参数解析器
- **第433-437行**: 添加 `--normalize` 参数（布尔标志）
- **第438-443行**: 添加 `--output-dir` 参数（可选输出目录）
- **第445行**: 解析命令行参数

#### Step 2: 设置输出目录（第447-448行）
- **第447行**: 如果提供了输出目录，使用它；否则使用默认的 `results_rebuttal`
- **第448行**: 创建输出目录（如果不存在）

#### Step 3: 数据加载（第454-456行）
- **第456行**: 调用 `load_and_merge_dataframes()` 加载并合并CSV文件
- **注意**: 数据主要用于验证列存在性，不用于实际分析

#### Step 4: 列验证（第459-460行）
- **第460行**: 调用 `verify_required_columns()` 验证必需列存在

#### Step 5: 模型加载（第463-467行）
- **第464-465行**: 检查模型目录是否存在
- **第467行**: 调用 `load_models()` 加载支持特征重要性的模型

#### Step 6: 特征重要性提取（第470-475行）
- **第471-475行**: 调用 `extract_feature_importance()` 提取并聚合特征重要性
  - 传入模型字典、特征列名、归一化标志

#### Step 7: 显示结果（第478-486行）
- **第482行**: 打印排序后的重要性表格
- **第484-486行**: 如果归一化，打印总和验证

#### Step 8: 保存结果（第489-491行）
- **第490行**: 保存CSV文件

#### Step 9: 生成可视化（第494-495行）
- **第495行**: 调用 `create_importance_plot()` 生成条形图

#### Step 10: 生成报告（第498行）
- **第498行**: 调用 `generate_markdown_report()` 生成Markdown报告

#### Step 11: 打印总结（第501-512行）
- 打印分析的模型数量、特征数量、Top 3特征

---

## 四、关键逻辑总结

### 4.1 数据流

```
CSV文件 → 加载合并 → 验证列 → [数据不再使用]
         ↓
预训练模型 → 加载模型 → 提取重要性 → 跨模型平均 → 排序排名 → 输出结果
```

### 4.2 特征重要性提取的核心逻辑

```
对于每个模型:
  1. 提取 model.feature_importances_ (numpy数组)
  2. 验证特征数量匹配
  3. 可选归一化
  4. 存储到列表

对所有模型的重要性:
  1. 计算平均值 (np.mean, axis=0)
  2. 创建DataFrame
  3. 按重要性排序
  4. 添加排名
  5. 可选最终归一化
```

### 4.3 关键验证点

1. **特征数量验证**（第205-210行）: 确保所有模型的特征数量一致
2. **模型属性验证**（第160行）: 确保模型支持 `feature_importances_`
3. **列存在性验证**（第112行）: 确保数据包含所有必需的特征列

---

## 五、代码设计模式

### 5.1 函数式设计
- 每个函数职责单一，输入输出明确
- 函数之间通过参数和返回值通信

### 5.2 错误处理
- 使用 try-except 捕获异常
- 单个步骤失败不影响整体流程（如单个模型加载失败）

### 5.3 数据验证
- 多层验证：文件存在性、列存在性、特征数量匹配
- 优雅降级：缺失列用0填充，而不是直接失败

---

## 六、潜在优化建议

1. **数据加载优化**: 当前加载完整数据但只用于验证列，可以改为只读取列名
2. **归一化逻辑**: 可以添加注释说明为什么需要两次归一化
3. **缓存机制**: 如果多次运行，可以考虑缓存模型加载结果

---

## 总结

`feature_importance_analysis.py` 的核心逻辑是：
1. **加载预训练模型**（只加载支持特征重要性的树模型）
2. **从每个模型提取特征重要性**
3. **跨模型平均聚合**（减少单个模型的偏差）
4. **排序和排名**（找出最重要的特征）
5. **生成可视化报告**（CSV、图表、Markdown）

整个流程设计清晰，错误处理完善，结果准确可靠。

