# Fundamental Analyzer LLM 算法逻辑分析

## 🎯 概述
`fundamental_analyzer_llm.py` 是一个基于GPT-4o-mini的LLM基本面分析器，专门用于自杀风险检测中的结构化文本分析。

## 📋 7个核心阶段

### Stage 1: 初始化和配置
- **API配置**: OHMYGPT_KEY, OHMYGPT_BASE_URL
- **模型选择**: gpt-4o-mini
- **系统提示词**: 专门设计的心理分析师角色提示词
- **数据结构**: LLMFundamentalMetrics (dataclass)

### Stage 2: API调用机制
- **请求头设置**: Content-Type, Authorization
- **消息构建**: system prompt + user prompt
- **参数配置**: 
  - `temperature=0.1` (低温度确保稳定性)
  - `max_tokens=256` (足够生成完整JSON响应)
  - `response_format={'type': 'json_object'}` (强制JSON输出)
- **错误处理**: RequestException, KeyError, IndexError

### Stage 3: 数据处理流程
```
输入文本 → LLM API调用 → JSON解析 → 字段验证 → 输出对象
```

### Stage 4: 数据结构设计
```python
@dataclass
class LLMFundamentalMetrics:
    suicide_intent: bool           # 自杀意图 (True/False)
    emotional_distress_level: str  # 情感痛苦程度 (low/medium/high)
    has_plan: bool                # 是否有计划 (True/False)
    is_metaphor: bool             # 是否为隐喻 (True/False)
    farewell_hint: bool           # 告别暗示 (True/False)
    reasoning: str                # 推理过程 (字符串)
    raw_llm_response: Dict[str, Any]  # 原始LLM响应
```

### Stage 5: 核心算法逻辑
```python
def analyze(self, text: str) -> LLMFundamentalMetrics:
    1. 调用 call_llm_api(system_prompt, text)
    2. 解析LLM响应 (JSON → Python字典)
    3. 构建结果对象 (提取字段 + 默认值处理)
```

### Stage 6: 集成点分析
- **四阶段架构中的角色**: Stage 1 基本面分析
- **数据流转换**: 原始文本 → 结构化指标 → 增强提示词 → 最终决策
- **与Stage 3的协作**: 提供基本面分析结果作为增强提示词的一部分

### Stage 7: 性能和质量保证
- **性能优化**: 低温度设置、限制token数、JSON格式
- **质量保证**: 结构化输出、字段验证、异常处理、日志记录

## 🔍 6个分析维度

| 维度 | 类型 | 说明 |
|------|------|------|
| `suicide_intent` | boolean | 是否存在可信的自杀威胁或表达 |
| `emotional_distress_level` | string | 情感痛苦程度 (low/medium/high) |
| `has_plan` | boolean | 是否提到具体计划、方法或时间 |
| `is_metaphor` | boolean | 是否为隐喻或夸张表达 |
| `farewell_hint` | boolean | 是否存在告别或告别暗示 |
| `reasoning` | string | LLM的判断理由和推理过程 |

## 🛡️ 错误处理机制

1. **JSON解析失败**: 返回默认值
2. **字段缺失**: 使用`get()`方法提供默认值
3. **API调用失败**: 返回错误信息
4. **响应格式错误**: 异常捕获和日志记录

## 🎯 算法特点

- **单一职责**: 专门用于基本面分析
- **无状态**: 每次调用独立
- **可配置**: 支持自定义系统提示词
- **鲁棒性**: 完善的错误处理
- **可解释性**: 保留推理过程

## 🔄 在四阶段架构中的作用

```
原始文本 → [Stage 1: 基本面分析] → 结构化指标 → [Stage 3: 三层精处理] → 最终决策
```

## 💡 技术优势

1. **智能分析**: 基于GPT-4o-mini的强大理解能力
2. **结构化输出**: 标准化的6维度评估
3. **可解释性**: 提供详细的推理过程
4. **鲁棒性**: 多层错误处理机制
5. **集成性**: 与四阶段架构无缝协作

## 🚀 实现亮点

- **强制JSON输出**: 确保响应格式一致性
- **低温度设置**: 保证输出稳定性
- **原始数据保留**: 便于审计和调试
- **类型安全**: 明确的类型注解
- **可扩展性**: 易于添加新字段

