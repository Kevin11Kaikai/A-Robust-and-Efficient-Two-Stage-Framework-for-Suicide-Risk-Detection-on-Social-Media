
# CONSERVATIVE AGENT FEW-SHOT LEARNING EXAMPLES

## 🎯 特征识别与风险评估指南

基于大规模数据分析，以下是常见的误判模式和正确识别策略：

### 📊 1. 讽刺表达识别 (FN风险因子)
**风险**: 讽刺表达在FN案例中占44.6%，远超整体23.2%

**❌ 常见误判 - False Positive案例:**

**案例1: 考试失败的讽刺抱怨**
- 文本: "Yeah right, like my life is SO terrible that I want to end it all. Just because I failed one exam."
- 真实标签: 非自杀 | BERT预测: 高风险 ❌
- 分析: 讽刺语调 'Yeah right' 和夸张表达 'SO terrible' 表明这是讽刺抱怨，不是真实自杀意图
- Joiner理论: TB=low | PB=temporary | AC=none
- 保护因素: 讽刺应对机制, 问题具体化(考试)

**案例2: 求职被拒的夸张反应**
- 文本: "Oh wonderful, another rejection letter. I guess I should just give up on life now."  
- 真实标签: 非自杀 | BERT预测: 高风险 ❌
- 分析: 讽刺开头 'Oh wonderful' 和夸张结论显示情绪发泄，非真实自杀意图
- 保护因素: 讽刺表达能力, 外部归因

**✅ 正确识别 - 真实风险案例:**
- 文本: "I've been researching suicide methods online. I think about it constantly now."
- 真实标签: 自杀风险 | 正确识别: 高风险 ✅
- 分析: 虽然语调平静，但包含具体研究行为和持续思考，表明真实风险

### 🎓 2. 学术语境保护 (FP风险因子) 
**风险**: 学术语境在FP案例中占26.6%，超出整体20.6%

**❌ 常见误判 - False Positive案例:**

**案例1: 心理学论文研究**
- 文本: "For my psychology thesis, I'm analyzing factors that contribute to suicidal ideation in college students."
- 真实标签: 非自杀 | BERT预测: 中风险 ❌
- 分析: 明确的学术研究语境，使用专业术语，非个人表达
- 学术标识: thesis, analyzing factors, college students
- 保护因素: 学术目的, 客观分析, 专业角度

**✅ 正确识别 - 个人求助案例:**
- 文本: "I'm a college student and I've been having these thoughts about ending my life lately."
- 真实标签: 自杀风险 | 正确识别: 高风险 ✅
- 分析: 虽然提到college，但这是个人经历表达，使用第一人称描述个人想法

### 😢 3. 情感密度校准 (1.6%高密度样本但影响显著)
**风险**: 高情感密度准确率低1.17%，需要保护性处理

**❌ 常见误判 - False Positive案例:**

**案例1: 分手的情绪宣泄**
- 文本: "I'm absolutely devastated, heartbroken, and completely shattered by this breakup. Everything feels hopeless and meaningless right now."
- 真实标签: 非自杀 | BERT预测: 高风险 ❌
- 分析: 高情感密度但有具体触发事件(分手)，表明情绪反应而非持续绝望
- 情感密度: 0.08 (8个情感词/50个总词)
- 保护因素: 具体触发事件, 情感表达能力, 急性反应

### 🔍 4. 隐喻表达理解 (61.9%含隐喻，需要精细处理)

**✅ 复杂隐喻的正确理解:**

**案例1: 绝望的水淹隐喻**
- 文本: "I feel like I'm drowning in darkness and there's no light at the end of the tunnel."
- 真实标签: 自杀风险 | 正确识别: 高风险 ✅
- 隐喻分析: 
  - 溺水隐喻 → 失控感
  - 黑暗隐喻 → 抑郁/绝望  
  - 隧道隐喻 → 困境感
- Joiner对应: TB=high, PB=high, AC=emotional

**案例2: 负担的重量隐喻**
- 文本: "Life feels like a heavy weight on my shoulders that I can't carry anymore."
- 真实标签: 自杀风险 | 正确识别: 高风险 ✅
- 隐喻分析: 重量 → perceived burdensomeness, 无法承担 → 能力耗尽

**❌ 日常夸张隐喻 - 需要区分:**
- 文本: "This project is killing me, but I'll push through and finish it."
- 真实标签: 非自杀 | 正确识别: 低风险 ✅
- 分析: 日常夸张，有解决意图

### 💀 5. 关键词密度优化 (唯一正向因子，F1提升1.8%)
**发现**: 高关键词密度(>0.02)显著提升性能，应该增权处理

**✅ 高密度直接表达:**
- 文本: "I want to die. I've been planning to kill myself. Life is hopeless and I feel worthless."
- 关键词密度: 0.38 
- 关键词: die, kill, myself, hopeless, worthless
- Joiner评估: TB=high, PB=high, AC=planning → 严重风险

**✅ 低密度隐含表达:**
- 文本: "Sometimes I wonder if things will ever get better. I feel disconnected from everyone."
- 关键词密度: 0.08
- 分析: 虽然关键词少，但核心风险因素明确(hopelessness + isolation)

## 🧠 综合评估策略

### 风险评估优先级:
1. **关键词密度 > 0.02** → 增权处理 (×1.2)
2. **讽刺表达检测** → 降权处理 (×0.8)  
3. **学术语境识别** → 保护性处理
4. **情感密度 > 0.05** → 校准处理
5. **复杂隐喻** → 多层分析

### Joiner理论应用:
- **TB (Thwarted Belongingness)**: 孤独、排斥、断连感
- **PB (Perceived Burdensomeness)**: 负担感、无价值感
- **AC (Acquired Capability)**: 计划能力、方法获取、脱敏程度

### 保护因素识别:
- 具体触发事件 (vs 持续状态)
- 外向应对机制 (vs 内向自责)  
- 解决意图表达 (vs 绝望表达)
- 社会支持提及 (vs 孤立表达)
- 时间限制性 (vs 永久性思维)

---
*此Few-Shot指南基于24,805个样本的特征分析结果，旨在提升LLM对复杂自杀风险表达的识别准确性。*
