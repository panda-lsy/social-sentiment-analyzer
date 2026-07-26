"""情感分析模块 - 基于 OpenVINO + Qwen3.5-4B 的本地推理"""

import os
import json
import re
import logging
from typing import Optional

import numpy as np

from .config import (
    LLM_MODEL_PATH,
    LLM_MODEL_ID,
    DEVICE,
    LLM_MAX_NEW_TOKENS,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    LLM_TOP_K,
    LLM_PRESENCE_PENALTY,
    BATCH_SIZE,
)

logger = logging.getLogger(__name__)

# 全局模型实例（延迟加载）
_ov_pipe = None


def _get_pipeline():
    """延迟加载 OpenVINO 优化后的 Qwen3.5-4B 模型"""
    global _ov_pipe
    if _ov_pipe is not None:
        return _ov_pipe

    try:
        from optimum.intel import OVModelForCausalLM
        from transformers import AutoTokenizer

        logger.info("正在加载 Qwen3.5-4B OpenVINO 模型 (设备: %s)...", DEVICE)

        # 尝试加载本地 OpenVINO IR 模型，回退到从 ModelScope 下载
        model_path = LLM_MODEL_PATH
        if not os.path.exists(model_path):
            logger.warning("本地模型路径不存在，尝试从 ModelScope 下载...")
            model_path = LLM_MODEL_ID

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = OVModelForCausalLM.from_pretrained(
            model_path,
            device=DEVICE,
            trust_remote_code=True,
            ov_config={
                "PERFORMANCE_HINT": "LATENCY",
                "CACHE_DIR": "",
            },
        )

        _ov_pipe = {"model": model, "tokenizer": tokenizer}
        logger.info("Qwen3.5-4B 模型加载完成")
        return _ov_pipe

    except Exception as e:
        logger.error("模型加载失败: %s", e)
        raise


def _strip_think_tags(text: str) -> str:
    """
    移除 Qwen3.5 思考模式的 <think>...</think> 标签内容。
    Qwen3.5 默认输出 <think>\\n...\\n</think>\\n\\n 在正式回答之前。
    """
    # 移除完整的 think 块
    cleaned = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    # 如果 think 标签未闭合（生成被截断），移除从 <think> 到末尾
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


def _build_prompt(comments: list[str]) -> str:
    """构建情感分析 prompt（禁用思考模式以加速推理）"""
    comments_text = "\n".join(
        f"{i + 1}. {c[:200]}" for i, c in enumerate(comments)
    )

    prompt = f"""你是一个专业的社交媒体舆情分析师。请分析以下评论数据，返回 JSON 格式结果。

/no_think

评论列表：
{comments_text}

请对每条评论分析：
1. sentiment: 情感极性（"正面" / "负面" / "中性"）
2. score: 情绪强度评分（0-100，50为中性）
3. topic: 话题分类（如"产品质量"、"价格"、"物流"、"客服"、"外观"等）
4. keyword: 关键词（1-3个）

同时提供整体摘要：
- positive_count: 正面数量
- negative_count: 负面数量
- neutral_count: 中性数量
- top_topics: 最热门的3个话题
- overall_sentiment: 整体情感倾向

请严格返回以下 JSON 格式（不要包含其他内容）：
```json
{{
  "summary": {{
    "positive_count": 0,
    "negative_count": 0,
    "neutral_count": 0,
    "top_topics": [],
    "overall_sentiment": ""
  }},
  "details": [
    {{
      "index": 1,
      "sentiment": "",
      "score": 50,
      "topic": "",
      "keyword": ""
    }}
  ]
}}
```"""
    return prompt


def _parse_llm_response(response: str) -> dict:
    """解析 LLM 返回的 JSON 结果（先过滤 think 标签）"""
    # 先移除 Qwen3.5 的思考内容
    response = _strip_think_tags(response)

    # 提取 JSON 块
    json_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
    if json_match:
        json_str = json_match.group(1)
    else:
        # 尝试直接解析
        json_str = response.strip()

    try:
        result = json.loads(json_str)
        return result
    except json.JSONDecodeError:
        logger.warning("LLM 返回格式异常，尝试修复...")
        # 尝试提取最外层花括号
        brace_match = re.search(r"\{.*\}", response, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group())
            except json.JSONDecodeError:
                pass
        return {"summary": {}, "details": []}


def analyze_sentiment(comments: list[str]) -> dict:
    """
    对评论列表进行情感分析

    Args:
        comments: 评论文本列表

    Returns:
        {
            "summary": {
                "total": int,
                "positive": int,
                "negative": int,
                "neutral": int,
                "top_topics": list[str],
                "overall_sentiment": str
            },
            "details": [
                {"content": str, "sentiment": str, "score": int, "topic": str, "keyword": str}
            ]
        }
    """
    if not comments:
        return {
            "summary": {
                "total": 0,
                "positive": 0,
                "negative": 0,
                "neutral": 0,
                "top_topics": [],
                "overall_sentiment": "无数据",
            },
            "details": [],
        }

    try:
        pipe = _get_pipeline()
    except Exception:
        # 模型加载失败时回退到 SnowNLP 轻量分析
        logger.warning("LLM 不可用，回退到 SnowNLP 轻量分析")
        return _fallback_sentiment(comments)

    model = pipe["model"]
    tokenizer = pipe["tokenizer"]

    all_details = []
    all_topics = []

    # 分批处理
    for i in range(0, len(comments), BATCH_SIZE):
        batch = comments[i : i + BATCH_SIZE]
        prompt = _build_prompt(batch)

        # 构建对话消息
        messages = [
            {"role": "system", "content": "你是一个专业的社交媒体舆情分析师。"},
            {"role": "user", "content": prompt},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer([text], return_tensors="pt")

        # 生成（Qwen3.5 非思考模式推荐参数）
        generate_kwargs = {
            "max_new_tokens": LLM_MAX_NEW_TOKENS,
            "temperature": LLM_TEMPERATURE,
            "top_p": LLM_TOP_P,
            "do_sample": True,
        }

        # Qwen3.5 支持 top_k 和 presence_penalty
        try:
            output_ids = model.generate(
                **inputs,
                **generate_kwargs,
                top_k=LLM_TOP_K,
                repetition_penalty=1.0,
            )
        except TypeError:
            # 部分推理后端不支持 top_k，回退
            output_ids = model.generate(**inputs, **generate_kwargs)

        # 截取生成部分
        generated_ids = output_ids[0][len(inputs["input_ids"][0]) :]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True)

        result = _parse_llm_response(response)

        # 合并结果
        for detail in result.get("details", []):
            idx = detail.get("index", 0) - 1
            if 0 <= idx < len(batch):
                all_details.append(
                    {
                        "content": batch[idx],
                        "sentiment": detail.get("sentiment", "中性"),
                        "score": detail.get("score", 50),
                        "topic": detail.get("topic", "其他"),
                        "keyword": detail.get("keyword", ""),
                    }
                )
                all_topics.append(detail.get("topic", "其他"))

    # 统计汇总
    positive = sum(1 for d in all_details if d["sentiment"] == "正面")
    negative = sum(1 for d in all_details if d["sentiment"] == "负面")
    neutral = sum(1 for d in all_details if d["sentiment"] == "中性")

    # 话题频次统计
    from collections import Counter
    topic_counter = Counter(all_topics)
    top_topics = [t for t, _ in topic_counter.most_common(5)]

    # 整体情感倾向
    if positive > negative * 2:
        overall = "整体偏正面"
    elif negative > positive * 2:
        overall = "整体偏负面"
    elif positive > negative:
        overall = "整体略偏正面"
    elif negative > positive:
        overall = "整体略偏负面"
    else:
        overall = "整体中性"

    return {
        "summary": {
            "total": len(all_details),
            "positive": positive,
            "negative": negative,
            "neutral": neutral,
            "top_topics": top_topics,
            "overall_sentiment": overall,
        },
        "details": all_details,
    }


def _fallback_sentiment(comments: list[str]) -> dict:
    """SnowNLP 回退分析（当 LLM 不可用时）"""
    from snownlp import SnowNLP

    details = []
    for comment in comments:
        try:
            s = SnowNLP(comment)
            score = int(s.sentiments * 100)
            if score >= 65:
                sentiment = "正面"
            elif score <= 35:
                sentiment = "负面"
            else:
                sentiment = "中性"
        except Exception:
            score = 50
            sentiment = "中性"

        details.append(
            {
                "content": comment,
                "sentiment": sentiment,
                "score": score,
                "topic": "其他",
                "keyword": "",
            }
        )

    positive = sum(1 for d in details if d["sentiment"] == "正面")
    negative = sum(1 for d in details if d["sentiment"] == "负面")
    neutral = sum(1 for d in details if d["sentiment"] == "中性")

    return {
        "summary": {
            "total": len(details),
            "positive": positive,
            "negative": negative,
            "neutral": neutral,
            "top_topics": ["其他"],
            "overall_sentiment": "轻量分析模式",
        },
        "details": details,
    }
