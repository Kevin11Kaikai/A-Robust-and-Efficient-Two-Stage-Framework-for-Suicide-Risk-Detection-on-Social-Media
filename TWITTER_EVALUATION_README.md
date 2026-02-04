# Twitter Suicide Detection Evaluation

这个文档介绍如何使用 `evaluate_twitter.py` 脚本来评估模型在Twitter数据集上的表现。

## 数据集格式

Twitter数据集应该包含以下列：
- `Tweet`: 推文文本内容
- `Suicide`: 标签 ("Not Suicide post" 或 "Potential Suicide post")

## 快速开始

### 方法1: 使用PowerShell脚本 (推荐)
```powershell
# 在Windows PowerShell中运行
.\run_twitter_evaluation.ps1
```

### 方法2: 直接运行Python脚本
```bash
python scripts/evaluate_twitter.py \
    --model_dir models_general/ \
    --twitter_data "Suicide_dataset/Tweet_Suicide_Splits/Suicide_Ideation_Dataset(Twitter-based).csv" \
    --output_dir output/twitter_evaluation/ \
    --error_analysis \
    --export_logits
```

## 参数说明

- `--model_dir`: 训练好的模型目录 (默认: models_general/)
- `--twitter_data`: Twitter数据集文件路径
- `--output_dir`: 输出结果目录 (默认: output/twitter_evaluation/)
- `--batch_size`: 批处理大小 (默认: 32)
- `--max_length`: BERT最大序列长度 (默认: 128)
- `--test_split`: 测试集比例 (默认: 0.2)
- `--random_seed`: 随机种子 (默认: 42)
- `--error_analysis`: 导出错误分析文件
- `--export_logits`: 导出原始logits用于校准分析

## 输出文件

评估完成后，会在输出目录生成以下文件：

### 主要结果文件
1. **`twitter_evaluation_results_YYYYMMDD_HHMMSS.json`**: 
   - 完整的性能指标和元数据
   - 包含样本级别的预测结果

2. **`twitter_detailed_results_YYYYMMDD_HHMMSS.csv`**: 
   - 详细的每个样本结果
   - 包含原文、真实标签、预测标签、置信度等

### 错误分析文件 (如果使用 --error_analysis)
3. **`twitter_false_positives.csv`**: 假阳性样本
4. **`twitter_false_negatives.csv`**: 假阴性样本
5. **`twitter_high_confidence_false_positives.csv`**: 高置信度假阳性
6. **`twitter_high_confidence_false_negatives.csv`**: 高置信度假阴性

### Logits文件 (如果使用 --export_logits)
7. **`twitter_logits_YYYYMMDD_HHMMSS.json`**: 原始logits和预测概率

## 评估指标

脚本会计算以下指标：

### 基础指标
- 准确率 (Accuracy)
- 精确率 (Precision) - 分别针对自杀和非自杀类别
- 召回率 (Recall) - 分别针对自杀和非自杀类别
- F1分数 (F1-Score) - 分别针对自杀和非自杀类别

### 高级指标
- 敏感性 (Sensitivity/True Positive Rate)
- 特异性 (Specificity/True Negative Rate)
- 假阳性率 (False Positive Rate)
- 假阴性率 (False Negative Rate)
- 自杀检测率 (Suicide Detection Rate)

### 置信度分析
- 正确预测的平均置信度
- 错误预测的平均置信度
- 各类预测的置信度分布

## 示例输出

```
📊 DATASET OVERVIEW:
   Total samples: 1431
   Suicide samples: 715 (50.0%)
   Non-suicide samples: 716 (50.0%)
   Overall accuracy: 0.8547 (85.5%)

🎯 CLASS-SPECIFIC PERFORMANCE:
   Non-Suicide Class:
     Precision: 0.8421 (84.2%)
     Recall:    0.8715 (87.2%)
     F1-Score:  0.8566

   Suicide Class:
     Precision: 0.8679 (86.8%)
     Recall:    0.8378 (83.8%)
     F1-Score:  0.8526
```

## 注意事项

1. **数据格式**: 确保Twitter数据集包含正确的列名 (`Tweet`, `Suicide`)
2. **模型兼容性**: 确保模型目录包含BERT模型文件
3. **内存使用**: 如果数据集很大，可以调整 `batch_size` 参数
4. **随机性**: 使用固定的 `random_seed` 确保结果可重现

## 故障排除

### 常见错误
1. **模型未找到**: 检查 `--model_dir` 路径是否正确
2. **数据文件未找到**: 检查 `--twitter_data` 路径是否正确
3. **内存不足**: 减小 `batch_size` 或 `max_length`
4. **CUDA错误**: 设置 `--device cpu` 使用CPU

### 获取帮助
```bash
python scripts/evaluate_twitter.py --help
```
