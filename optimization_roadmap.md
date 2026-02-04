# 基于特征分析的系统优化执行计划

## Phase 1: V2配置增强 (本周)
1. **集成特征洞察到V2 Configs**
   - 修改 config_bullish_v2.py：加入讽刺检测、关键词密度平衡
   - 修改 config_expert_tuned_v2.py：加入学术语境识别、隐喻理解
   - 修改 config_bearish_v2.py：加入情感密度校准、保护性因子

2. **测试V2配置效果**
   ```bash
   # 运行V2配置测试
   python Two_stage_weighted_voting.py --use_v2_configs --data_path ./Suicide_dataset/New_test.csv
   
   # 对比V1 vs V2性能
   python scripts/compare_v1_v2_performance.py
   ```

## Phase 2: 消融实验验证 (下周)
1. **运行六个特征分析脚本**
   ```bash
   # 确保有最新的评估结果
   python scripts/evaluate.py --export_results_csv output/evaluate/best_results_0909.csv
   
   # 运行所有特征分析
   python scripts/analyze_sarcasm_impact.py --results_csv output/evaluate/best_results_0909.csv
   python scripts/analyze_academic_context_impact.py --results_csv output/evaluate/best_results_0909.csv
   python scripts/analyze_metaphor_impact_on_bert.py --results_csv output/evaluate/best_results_0909.csv
   python scripts/analyze_text_length_impact.py --results_csv output/evaluate/best_results_0909.csv
   python scripts/analyze_emotional_density_impact.py --results_csv output/evaluate/best_results_0909.csv
   python scripts/analyze_suicide_keyword_density_impact.py --results_csv output/evaluate/best_results_0909.csv
   ```

2. **设计并执行消融实验**
   ```bash
   # 生成消融实验配置
   python ablation_experiment_design.py
   
   # 执行关键消融实验
   python run_ablation_experiments.py --experiments full_features,no_sarcasm,no_academic,minimal
   ```

## Phase 3: 路由策略优化 (下下周)
1. **实施基于特征的路由**
   - 集成 feature_based_routing_optimizer.py 到主系统
   - 基于分析结果优化Stage-1路由阈值
   - 测试多标准路由策略的效果

2. **性能验证与调优**
   ```bash
   # 测试优化后的路由策略
   python Two_stage_weighted_voting.py --routing_strategy feature_based --analyze_routing_decisions
   
   # 分析路由效果
   python scripts/analyze_routing_effectiveness.py
   ```

## Phase 4: 系统集成与部署 (第四周)
1. **最终系统集成**
   - 将所有优化集成到生产版本
   - 进行全面的回归测试
   - 准备部署文档

2. **持续监控机制**
   - 设置特征分布监控
   - 建立性能退化检测
   - 实施A/B测试框架

## 预期里程碑
- **Week 1**: V2配置准备就绪，初步性能提升3-5%
- **Week 2**: 消融实验完成，特征重要性量化
- **Week 3**: 智能路由实施，Stage1覆盖率达25%
- **Week 4**: 系统优化完成，整体性能提升5-8%

## 成功指标
✅ False Positive Rate 降低 10-15%
✅ False Negative Rate 降低 8-12%  
✅ 整体 F1-score 提升 3-5%
✅ Stage1 直通率达到 25%
✅ 平均响应时间减少 20%
