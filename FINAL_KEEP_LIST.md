# Final Keep List (GitHub Upload)

这份清单是在 `scripts_rebuttal/` 与 `original_script/` 的依赖关系基础上，输出的**最终可上传集合**。默认目标：保留最小可运行核心，并附带常用扩展与必要文档/配置。

## A. 必留核心代码（最小可运行）

### 入口脚本
- `scripts_rebuttal/train.py`
- `scripts_rebuttal/train_roberta.py`
- `scripts_rebuttal/train_deberta.py`
- `scripts_rebuttal/Two_stage_weighted_voting_with_checkpoint.py`
- `scripts/train.py`
- `scripts/evaluate.py`

### 核心模块（被入口直接依赖）
- `src/model.py`
- `src/dataset.py`
- `src/preprocess.py`
- `src/analyze.py`

### RoBERTa / DeBERTa 支持
- `src_rebuttal/dataset_roberta.py`
- `src_rebuttal/model_roberta.py`
- `src_rebuttal/preprocess_roberta.py`
- `src_rebuttal/dataset_deberta.py`
- `src_rebuttal/model_deberta.py`
- `src_rebuttal/preprocess_deberta.py`

### LLM 基本面分析
- `fundamental_script/fundamental_analyzer_llm.py`

### 提示词配置（两阶段投票依赖）
- `prompting_script/config_bullish.py`
- `prompting_script/config_bearish.py`
- `prompting_script/config_expert_tuned.py`

### 原始版本（保留 1 个）
- `original_script/Two_stage_weighted_voting_with_checkpoint.py`

## B. 推荐保留（常用扩展）

### scripts_rebuttal 分析/可视化
- `scripts_rebuttal/experiment_b_high_confidence_error.py`
- `scripts_rebuttal/extract_features_and_visualize.py`
- `scripts_rebuttal/visualize_bert_three_groups_tsne.py`
- `scripts_rebuttal/visualize_roberta_three_groups_tsne.py`
- `scripts_rebuttal/visualize_deberta_three_groups_tsne.py`
- `scripts_rebuttal/visualize_hce.py`
- `scripts_rebuttal/analyze_psych_features.py`
- `scripts_rebuttal/feature_importance_analysis.py`
- `scripts_rebuttal/test_ml_optimization_methods.py`
- `scripts_rebuttal/evaluate.py`

### src/analysis（统计与评估工具）
- `src/analysis/compare_ablation_by_source_stage.py`
- `src/analysis/compute_bert_llm_agents_voting.py`
- `src/analysis/compute_bert_stage1_confusion.py`
- `src/analysis/dataset_statistics.py`
- `src/analysis/merge_sd_confusion_matrices.py`
- `src/analysis/stage_source_distribution.py`

## C. 必留配置/示例
- `requirements.txt`
- `prompting_script/apikey.example.py`
- `train_fundamental/config_example.json`
- `train_fundamental/fusion_eval_example.csv`
- `scripts/routing_scripts/summary.csv`

## D. 文档（建议保留）
- 根目录 `*.md`（研究/实验说明类）
- `ICLR_Paper/`
- `Progress_Report/`

## E. 明确不上传

### 密钥
- `prompting_script/apikey.py`（必须忽略）

### 数据/模型/结果/缓存
- `data/`
- `Suicide_dataset/`
- `Implicit_dataset/`
- `models/`
- `models_general/`
- `fundamental_models/`
- `evaluation_results/`
- `output/`
- `logs/`
- `analysis_charts/`
- `gpt5_validation_visualizations/`
- `results_rebuttal/`
- `__pycache__/`, `*.pyc`, `.pytest_cache/`
- `*.pkl`, `*.safetensors`
- 生成物：`*.csv`, `*.json`, `*.png`, `*.jpg`, `*.jpeg`（除非是配置/示例）

---

如果你希望我“按这个清单生成最终可提交目录”，我可以自动把其余内容移动到 `backup_ignored/`（不删除）。
