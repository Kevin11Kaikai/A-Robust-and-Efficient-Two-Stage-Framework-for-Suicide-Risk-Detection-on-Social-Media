# API密钥示例（不要提交真实密钥）
# 使用方式：复制为 apikey.py 或设置环境变量
import os

# OhMyGPT API密钥（优先从环境变量读取）
OHMYGPT_KTY = os.environ.get("OHMYGPT_KEY", "")

# OpenAI API密钥（如需）
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
