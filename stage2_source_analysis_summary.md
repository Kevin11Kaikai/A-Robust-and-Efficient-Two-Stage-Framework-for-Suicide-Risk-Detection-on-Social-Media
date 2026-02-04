# Stage 2 Performance Analysis by Data Source

## Overview
This analysis examines the performance of different voting methods for stage 2 samples, broken down by data source (Suicide_Detection vs implicit_suicide).

## Data Summary
- **Total Stage 2 Samples**: 9,124
- **Suicide_Detection samples**: 7,519 (82.4%)
- **implicit_suicide samples**: 1,605 (17.6%)

## Results Summary

### Suicide_Detection Dataset (7,519 samples)

| Method | Accuracy | Precision | Recall | F1-Score |
|--------|----------|-----------|--------|----------|
| Bullish Agent | 82.15% | 81.73% | 99.90% | 89.91% |
| Bearish Agent | 92.71% | 95.53% | 95.30% | 95.42% |
| Expert Agent | 90.48% | 96.59% | 91.26% | 93.85% |
| Majority Voting (All Agents) | 92.71% | 95.53% | 95.30% | 95.42% |
| Two-Stage Voting | **95.08%** | **95.17%** | **98.83%** | **96.97%** |

**Key Insights for Suicide_Detection:**
- Two-Stage Voting shows the best overall performance with 96.97% F1-score
- Two-Stage Voting improves F1-score by +1.55% over Majority Voting
- Bearish Agent and Majority Voting perform identically (95.42% F1-score)
- Bullish Agent has highest recall (99.90%) but lowest precision (81.73%)

### implicit_suicide Dataset (1,605 samples)

| Method | Accuracy | Precision | Recall | F1-Score |
|--------|----------|-----------|--------|----------|
| Bullish Agent | 100.00% | 100.00% | 100.00% | 100.00% |
| Bearish Agent | 99.07% | 100.00% | 99.07% | 99.53% |
| Expert Agent | 89.22% | 100.00% | 89.22% | 94.30% |
| Majority Voting (All Agents) | 99.07% | 100.00% | 99.07% | 99.53% |
| Two-Stage Voting | 98.63% | 100.00% | 98.63% | 99.31% |

**Key Insights for implicit_suicide:**
- Bullish Agent achieves perfect performance (100% across all metrics)
- Two-Stage Voting shows slight decrease in F1-score (-0.22%) compared to Majority Voting
- All methods achieve perfect precision (100%) on this dataset
- Bearish Agent and Majority Voting perform identically (99.53% F1-score)

## Comparative Analysis

### Performance by Data Source
1. **implicit_suicide dataset** shows consistently higher performance across all methods
2. **Suicide_Detection dataset** is more challenging, with larger performance variations between methods

### Two-Stage Voting Effectiveness
- **Suicide_Detection**: Two-Stage Voting provides meaningful improvement (+1.55% F1-score)
- **implicit_suicide**: Two-Stage Voting shows marginal decrease (-0.22% F1-score)

### Agent Performance Patterns
- **Bullish Agent**: High recall, variable precision across datasets
- **Bearish Agent**: Consistent high performance, matches Majority Voting results
- **Expert Agent**: Balanced performance with high precision

## Files Generated
- `stage2_performance_suicide_detection.csv` - Detailed metrics for Suicide_Detection dataset
- `stage2_performance_implicit_suicide.csv` - Detailed metrics for implicit_suicide dataset
- `analyze_stage2_by_source.py` - Analysis script used to generate results

## Conclusion
The analysis reveals that Two-Stage Voting is most beneficial for the more challenging Suicide_Detection dataset, while the implicit_suicide dataset shows such high performance that the additional complexity of Two-Stage Voting provides minimal benefit.



