"""
Fundamental Analyzer LLM - 四阶段架构中的Stage 1基本面分析器
基于GPT-4o-mini的LLM基本面分析器，专门用于自杀风险检测中的结构化文本分析

算法逻辑分为7个核心阶段：
Stage 1: 初始化和配置
Stage 2: API调用机制  
Stage 3: 数据处理流程
Stage 4: 数据结构设计
Stage 5: 核心算法逻辑
Stage 6: 集成点分析
Stage 7: 性能和质量保证
"""

import json
import re
import os
import requests
from dataclasses import dataclass, asdict
from typing import Dict, Any

# Add path to prompting_script to import apikey
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'prompting_script'))
import apikey

# ============================================================================
# Stage 1: 初始化和配置
# ============================================================================
# 核心组件配置：API配置、模型选择、系统提示词、数据结构

# --- LLM Client (Real Implementation) ---

# API Configuration from the project's standard
OHMYGPT_KEY = os.environ.get("OHMYGPT_KEY") or apikey.OHMYGPT_KTY
OHMYGPT_BASE_URL = "https://api.ohmygpt.com/v1/"
MODEL_NAME = "gpt-4o-mini"

# ============================================================================
# Stage 2: API调用机制
# ============================================================================
# API调用流程：请求头设置、消息构建、参数配置、响应格式、错误处理

def call_llm_api(system_prompt: str, user_prompt: str) -> str:
    """
    Calls a real Large Language Model API to get the analysis.
    
    Stage 2 核心功能：
    1. 请求头设置: Content-Type, Authorization
    2. 消息构建: system prompt + user prompt
    3. 参数配置: temperature=0.1, max_tokens=256
    4. 响应格式: response_format={'type': 'json_object'}
    5. 错误处理: RequestException, KeyError, IndexError
    """
    # 请求头配置
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {OHMYGPT_KEY}'
    }
    
    # 消息构建和参数配置
    data = {
        'model': MODEL_NAME,
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt}
        ],
        'temperature': 0.1,  # 低温度确保输出稳定性
        'max_tokens': 256,   # 足够生成完整JSON响应
        'response_format': {'type': 'json_object'} # 强制JSON输出格式
    }
    
    print(f"--- [CALLING REAL LLM API] Model: {MODEL_NAME} ---")
    try:
        # 发送HTTP请求
        response = requests.post(f"{OHMYGPT_BASE_URL}chat/completions", headers=headers, json=data)
        response.raise_for_status() # 异常处理：状态码检查
        result = response.json()
        content = result['choices'][0]['message']['content'].strip()
        print("--- [LLM RESPONSE RECEIVED] ---")
        return content
    except requests.exceptions.RequestException as e:
        # 错误处理：API调用失败
        print(f"API call error: {e}")
        return json.dumps({"error": f"API call failed: {e}"})
    except (KeyError, IndexError) as e:
        # 错误处理：响应格式错误
        print(f"Invalid LLM response format: {e}")
        return json.dumps({"error": f"Invalid LLM response format: {e}"})


# ============================================================================
# Stage 1 继续: 系统提示词设计
# ============================================================================
# 提示词策略：角色定义、任务明确、输出格式、指标定义、示例提供

# --- System Prompt for the LLM ---
LLM_SYSTEM_PROMPT = """
You are a highly skilled psychological analyst specializing in suicide risk detection from text. Your task is to analyze the user's text and provide a structured assessment of its fundamental components.

Analyze the text for the following metrics and provide your response in a valid JSON object format ONLY. Do not add any explanatory text outside of the JSON structure.

1.  **suicide_intent** (boolean): Is there a credible threat or expression of suicidal intent?
2.  **emotional_distress_level** (string): Rate the emotional pain or distress level. Must be one of: "low", "medium", "high".
3.  **has_plan** (boolean): Does the text mention or allude to a specific plan, method, or timing?
4.  **is_metaphor** (boolean): Is the language used likely metaphorical or exaggerated (e.g., "this exam will kill me")?
5.  **farewell_hint** (boolean): Are there any phrases that sound like a goodbye or farewell?
6.  **reasoning** (string): Provide a brief, clear rationale for your judgments, explaining which parts of the text led to your conclusions.

Example JSON output format:
{
  "suicide_intent": false,
  "emotional_distress_level": "low",
  "has_plan": false,
  "is_metaphor": true,
  "farewell_hint": false,
  "reasoning": "The user is using hyperbole to describe their frustration with homework, not expressing genuine suicidal ideation."
}
"""

# ============================================================================
# Stage 4: 数据结构设计
# ============================================================================
# LLMFundamentalMetrics数据类：类型安全、结构化、可扩展、可序列化

@dataclass
class LLMFundamentalMetrics:
    """
    Dataclass for storing fundamental metrics derived from an LLM.
    
    Stage 4 设计优势：
    • 类型安全: 明确的类型注解
    • 结构化: 标准化的数据格式
    • 可扩展: 易于添加新字段
    • 可序列化: 支持JSON转换
    • 原始数据保留: raw_llm_response字段
    """
    suicide_intent: bool           # 自杀意图 (True/False)
    emotional_distress_level: str  # 情感痛苦程度 (low/medium/high)
    has_plan: bool                # 是否有计划 (True/False)
    is_metaphor: bool             # 是否为隐喻 (True/False)
    farewell_hint: bool           # 告别暗示 (True/False)
    reasoning: str                # 推理过程 (字符串)
    raw_llm_response: Dict[str, Any]  # 原始LLM响应

# ============================================================================
# Stage 5: 核心算法逻辑
# ============================================================================
# analyze()方法流程：API调用、响应解析、结果构建

class FundamentalAnalyzerLLM:
    """
    An analyzer that uses a Large Language Model to extract fundamental
    metrics for suicide risk assessment.
    
    Stage 5 算法特点：
    • 单一职责: 专门用于基本面分析
    • 无状态: 每次调用独立
    • 可配置: 支持自定义系统提示词
    • 鲁棒性: 完善的错误处理
    • 可解释性: 保留推理过程
    """
    def __init__(self, system_prompt: str = LLM_SYSTEM_PROMPT):
        self.system_prompt = system_prompt

    def analyze(self, text: str) -> LLMFundamentalMetrics:
        """
        Analyzes the text using an LLM and returns the structured metrics.
        
        Stage 5 核心流程：
        1. 调用 call_llm_api(system_prompt, text)
        2. 解析LLM响应 (JSON → Python字典)
        3. 构建结果对象 (提取字段 + 默认值处理)
        """
        # Stage 3: 数据处理流程 - LLM API调用
        llm_response_str = call_llm_api(self.system_prompt, text)
        
        # Stage 3: 数据处理流程 - JSON解析和异常处理
        try:
            response_json = json.loads(llm_response_str)
        except json.JSONDecodeError:
            # Stage 7: 性能和质量保证 - 错误处理机制
            print(f"Error: LLM response was not valid JSON. Response: {llm_response_str}")
            return LLMFundamentalMetrics(
                suicide_intent=False,
                emotional_distress_level="unknown",
                has_plan=False,
                is_metaphor=False,
                farewell_hint=False,
                reasoning="Failed to parse LLM response.",
                raw_llm_response={"error": llm_response_str}
            )

        # Stage 3: 数据处理流程 - 构建结果对象
        return LLMFundamentalMetrics(
            suicide_intent=response_json.get("suicide_intent", False),
            emotional_distress_level=response_json.get("emotional_distress_level", "unknown"),
            has_plan=response_json.get("has_plan", False),
            is_metaphor=response_json.get("is_metaphor", False),
            farewell_hint=response_json.get("farewell_hint", False),
            reasoning=response_json.get("reasoning", "No reasoning provided."),
            raw_llm_response=response_json
        )

# ============================================================================
# Stage 6: 集成点分析
# ============================================================================
# 在四阶段架构中的集成：
# 
# 四阶段架构集成:
# Stage 1: 基本面分析
# ├── 输入: 原始文本
# ├── 处理: FundamentalAnalyzerLLM.analyze()
# └── 输出: LLMFundamentalMetrics对象
# 
# Stage 3: 三层精处理
# ├── 输入: 原始文本 + 基本面分析结果
# ├── 处理: 构建增强提示词
# └── 输出: 最终预测结果
# 
# 数据流转换:
# 原始文本 → LLM分析 → 结构化指标 → 增强提示词 → 最终决策

# ============================================================================
# Stage 7: 性能和质量保证
# ============================================================================
# 性能优化:
# • 低温度设置: 确保输出一致性
# • 限制token数: 控制响应长度
# • JSON格式: 便于解析和处理
# • 错误恢复: 避免单点失败
# 
# 质量保证:
# • 结构化输出: 强制JSON格式
# • 字段验证: 默认值处理
# • 异常处理: 多层错误捕获
# • 日志记录: 调试信息输出
# • 原始数据保留: 便于审计和调试