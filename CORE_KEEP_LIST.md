# Core Keep List (Minimal Upload Set)

这份清单基于 `scripts_rebuttal/` 与 `original_script/` 的真实依赖关系整理，目标是保留**最小可运行核心**与**可选扩展**。

## 最小可运行核心

### 入口脚本
- `scripts_rebuttal/train.py`
- `scripts_rebuttal/train_roberta.py`
- `scripts_rebuttal/train_deberta.py`
- `scripts_rebuttal/Two_stage_weighted_voting_with_checkpoint.py`
- `scripts/train.py`
- `scripts/evaluate.py`

### 核心模块（直接依赖）
- `src/model.py`
- `src/dataset.py`
- `src/preprocess.py`
- `src/analyze.py`

### RoBERTa/DeBERTa 支持（被 scripts_rebuttal 引用）
- `src_rebuttal/dataset_roberta.py`
- `src_rebuttal/model_roberta.py`
- `src_rebuttal/preprocess_roberta.py`
- `src_rebuttal/dataset_deberta.py`
- `src_rebuttal/model_deberta.py`
- `src_rebuttal/preprocess_deberta.py`

### LLM 基本面分析
- `fundamental_script/fundamental_analyzer_llm.py`

### 提示词配置（LLM/投票依赖）
- `prompting_script/config_bullish.py`
- `prompting_script/config_bearish.py`
- `prompting_script/config_expert_tuned.py`

### 原始版本（保留 1 个核心版本即可）
- `original_script/Two_stage_weighted_voting_with_checkpoint.py`

## 可选扩展（需要才上传）

### 分析与可视化
- `scripts_rebuttal/experiment_b_high_confidence_error.py`
- `scripts_rebuttal/extract_features_and_visualize.py`
- `scripts_rebuttal/visualize_bert_three_groups_tsne.py`
- `scripts_rebuttal/visualize_roberta_three_groups_tsne.py`
- `scripts_rebuttal/visualize_deberta_three_groups_tsne.py`
- `scripts_rebuttal/visualize_hce.py`
- `scripts_rebuttal/analyze_psych_features.py`
- `scripts_rebuttal/feature_importance_analysis.py`
- `scripts_rebuttal/test_ml_optimization_methods.py`

### 扩展依赖（可选脚本需要）
- `scripts_rebuttal/evaluate.py`

### v2/v3 提示词（仅当使用 v2/v3 脚本）
- `prompting_script/config_bullish_v2.py`
- `prompting_script/config_bearish_v2.py`
- `prompting_script/config_expert_tuned_v2.py`
- `prompting_script/config_bullish_v3.py`
- `prompting_script/config_bearish_v3.py`
- `prompting_script/config_expert_tuned_v3.py`

## 密钥与隐私
- 不要上传 `prompting_script/apikey.py`
- 示例文件已提供：`prompting_script/apikey.example.py`
