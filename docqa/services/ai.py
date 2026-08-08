"""
AI 客户端：OpenAI 兼容协议 + Anthropic Claude 双协议，SSE 流式输出
- OpenAI 兼容：POST {base_url}/chat/completions（DeepSeek / OpenAI / Kimi / 通义千问…）
- Anthropic：官方 anthropic Python SDK（懒导入，未配置时不影响 openai 协议使用）
"""
import json
import logging
import os
import re

import requests

from config import DEFAULT_MODELS

logger = logging.getLogger(__name__)


class AiConfig:
    def __init__(self, provider: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, model: str | None = None):
        from config import AI_PROVIDER, AI_BASE_URL, AI_API_KEY, AI_MODEL
        self.provider = (provider or AI_PROVIDER).lower()
        self.base_url = (base_url or AI_BASE_URL).rstrip("/")
        self.api_key = api_key or AI_API_KEY
        self.model = model or AI_MODEL or DEFAULT_MODELS.get(self.provider, "")

    def require_key(self):
        if not self.api_key:
            raise ValueError("未配置 AI API Key：请设置环境变量 AI_API_KEY，或在页面「设置」中填写")


def stream_chat(cfg: AiConfig, system_prompt: str, user_content: str,
                on_delta, temperature: float = 0.3, max_tokens: int = 2000):
    """
    流式调用 AI，逐段回调 on_delta(text)。
    返回 (完整文本, prompt_tokens, completion_tokens)。
    注意：Anthropic Opus 4.7/4.8 不接受 temperature 参数，会自动省略。
    """
    if cfg.provider == "anthropic":
        return _stream_anthropic(cfg, system_prompt, user_content, on_delta, max_tokens)
    return _stream_openai(cfg, system_prompt, user_content, on_delta, temperature, max_tokens)


# ---------- OpenAI 兼容协议 ----------

def _stream_openai(cfg, system_prompt, user_content, on_delta, temperature, max_tokens):
    url = f"{cfg.base_url}/chat/completions"
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "stream": True,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    # 部分厂商不支持 stream_options，包一层 try
    try:
        payload["stream_options"] = {"include_usage": True}
    except Exception:
        pass

    resp = requests.post(url, json=payload, headers={
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }, stream=True, timeout=(10, 120))
    if resp.status_code != 200:
        raise RuntimeError(f"AI 接口错误 {resp.status_code}: {resp.text[:300]}")

    full = []
    prompt_tokens = completion_tokens = 0
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
        if delta:
            full.append(delta)
            on_delta(delta)
        usage = chunk.get("usage")
        if usage:
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
    return "".join(full), prompt_tokens, completion_tokens


# ---------- Anthropic Claude（官方 SDK） ----------

def _stream_anthropic(cfg, system_prompt, user_content, on_delta, max_tokens):
    try:
        from anthropic import Anthropic
    except ImportError:
        raise RuntimeError("使用 Anthropic 协议需要安装依赖：pip install anthropic")

    client = Anthropic(api_key=cfg.api_key, base_url=cfg.base_url)
    full = []
    prompt_tokens = completion_tokens = 0

    with client.messages.stream(
        model=cfg.model,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_content}],
    ) as stream:
        for text in stream.text_stream:
            full.append(text)
            on_delta(text)
        final = stream.get_final_message()
        if final.usage:
            prompt_tokens = final.usage.input_tokens
            completion_tokens = final.usage.output_tokens
    return "".join(full), prompt_tokens, completion_tokens


# ---------- RAG 提示词 ----------

def build_rag_prompt(context_blocks: list[dict], question: str) -> str:
    """组装 RAG 问答提示词：编号引用上下文 + 要求回答时标注引用编号"""
    parts = []
    for i, b in enumerate(context_blocks, 1):
        parts.append(f"[引用 {i}]（来自《{b['document']}》）\n{b['content']}")
    context = "\n\n".join(parts)

    return f"""你是一个严谨的知识库问答助手。

请根据下面提供的参考资料回答用户问题：

--- 参考资料开始 ---
{context}
--- 参考资料结束 ---

回答要求：
1. 优先依据参考资料回答；资料不足时明确说明"参考资料中未找到相关信息"，不要编造
2. 回答时在对应句子末尾标注引用编号，如「……这是关键机制[1]」
3. 使用中文，回答结构清晰，可适当使用 Markdown
4. 引用编号必须在参考资料的 [引用 N] 范围内

用户问题：{question}
"""
