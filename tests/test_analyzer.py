"""测试用例 - 情感分析与点赞预测模块"""

import json
import os
import sys
from pathlib import Path

import pytest
import numpy as np

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from server.predictor import extract_features, predict_likes, _heuristic_predict
from server.sentiment import _fallback_sentiment, _build_prompt, _parse_llm_response, _strip_think_tags


class TestFeatureExtraction:
    """测试评论特征提取"""

    def test_basic_features(self):
        """测试基本特征提取"""
        features = extract_features(
            comment="这个产品真好用！",
            timestamp="2025-03-30 19:30",
            user_level="3",
            sentiment_score=85.0,
        )
        assert features.shape == (10,)
        assert features[0] == 8  # content_length
        assert features[3] == 1  # has_exclamation (含 !)
        assert features[6] == 85.0  # sentiment_score
        assert features[7] == 3  # user_level

    def test_emoji_detection(self):
        """测试表情符号检测"""
        features = extract_features(comment="太好看了 😍😍😍")
        assert features[1] == 1  # has_emoji

    def test_no_emoji(self):
        """测试无表情"""
        features = extract_features(comment="普通评论没有表情")
        assert features[1] == 0  # has_emoji

    def test_mention_detection(self):
        """测试@提及检测"""
        features = extract_features(comment="安利给闺蜜 @小美")
        assert features[9] == 1  # has_mention

    def test_question_mark(self):
        """测试问号检测"""
        features = extract_features(comment="这是正品吗？")
        assert features[2] == 1  # has_question

    def test_default_values(self):
        """测试默认值"""
        features = extract_features(comment="测试")
        assert features[4] == 12  # default hour
        assert features[5] == 3   # default day_of_week
        assert features[7] == 0   # default user_level

    def test_invalid_timestamp(self):
        """测试无效时间戳"""
        features = extract_features(comment="测试", timestamp="invalid_time")
        assert features[4] == 12  # fallback to default

    def test_invalid_user_level(self):
        """测试无效用户等级"""
        features = extract_features(comment="测试", user_level="invalid")
        assert features[7] == 0


class TestHeuristicPredict:
    """测试启发式点赞预测"""

    def test_positive_prediction(self):
        """测试正向预测"""
        X = np.array([[50, 1, 0, 1, 20, 5, 80, 3, 15, 1]], dtype=np.float64)
        pred = _heuristic_predict(X)
        assert pred[0] > 0

    def test_zero_prediction(self):
        """测试零值边界"""
        X = np.array([[0, 0, 0, 0, 3, 1, 50, 0, 0, 0]], dtype=np.float64)
        pred = _heuristic_predict(X)
        assert pred[0] >= 0

    def test_batch_prediction(self):
        """测试批量预测"""
        X = np.array([
            [50, 1, 0, 1, 20, 5, 80, 3, 15, 1],
            [10, 0, 0, 0, 3, 1, 50, 0, 3, 0],
            [200, 1, 1, 1, 22, 6, 90, 5, 50, 1],
        ], dtype=np.float64)
        preds = _heuristic_predict(X)
        assert len(preds) == 3
        assert all(p >= 0 for p in preds)


class TestPredictLikes:
    """测试点赞预测接口"""

    def test_empty_input(self):
        """测试空输入"""
        result = predict_likes([])
        assert result["summary"]["total"] == 0

    def test_basic_prediction(self):
        """测试基本预测流程"""
        data = [
            {"content": "太好用了！", "timestamp": "2025-03-30 19:30", "user_level": "3"},
            {"content": "一般般", "timestamp": "2025-03-30 10:00", "user_level": "0"},
        ]
        result = predict_likes(data)
        assert result["summary"]["total"] == 2
        assert len(result["predictions"]) == 2
        assert "predicted_likes" in result["predictions"][0]
        assert "features" in result["predictions"][0]
        assert "confidence" in result["predictions"][0]

    def test_with_actual_likes(self):
        """测试带实际点赞的对比"""
        data = [
            {"content": "测试评论", "likes": 100, "timestamp": "2025-03-30 19:00", "user_level": "2"},
        ]
        result = predict_likes(data)
        assert result["predictions"][0]["actual_likes"] == 100.0


class TestSentimentFallback:
    """测试 SnowNLP 回退情感分析"""

    def test_basic_sentiment(self):
        """测试基本情感分析"""
        comments = ["这个东西太好了", "质量很差，不推荐", "还行吧"]
        result = _fallback_sentiment(comments)
        assert result["summary"]["total"] == 3
        assert len(result["details"]) == 3
        for detail in result["details"]:
            assert detail["sentiment"] in ["正面", "负面", "中性"]
            assert 0 <= detail["score"] <= 100

    def test_empty_input(self):
        """测试空输入"""
        result = _fallback_sentiment([])
        assert result["summary"]["total"] == 0


class TestPromptBuilding:
    """测试 LLM prompt 构建"""

    def test_prompt_structure(self):
        """测试 prompt 结构"""
        comments = ["评论1", "评论2"]
        prompt = _build_prompt(comments)
        assert "评论列表" in prompt
        assert "评论1" in prompt
        assert "评论2" in prompt
        assert "json" in prompt.lower()
        assert "sentiment" in prompt

    def test_prompt_with_long_comment(self):
        """测试长评论截断"""
        long_comment = "这是一个很长的评论" * 100
        prompt = _build_prompt([long_comment])
        # 应该被截断到 200 字符
        assert len(prompt) < len(long_comment) * 2


class TestLLMResponseParsing:
    """测试 LLM 响应解析"""

    def test_valid_json_block(self):
        """测试 JSON 代码块解析"""
        response = """```json
{"summary": {"positive_count": 1}, "details": [{"index": 1, "sentiment": "正面"}]}
```"""
        result = _parse_llm_response(response)
        assert result["summary"]["positive_count"] == 1
        assert result["details"][0]["sentiment"] == "正面"

    def test_raw_json(self):
        """测试裸 JSON 解析"""
        response = '{"summary": {}, "details": []}'
        result = _parse_llm_response(response)
        assert result["summary"] == {}

    def test_invalid_response(self):
        """测试无效响应"""
        response = "这不是JSON"
        result = _parse_llm_response(response)
        assert result == {"summary": {}, "details": []}

    def test_json_with_noise(self):
        """测试带噪声的 JSON"""
        response = """好的，以下是分析结果：
        {"summary": {"positive_count": 5}, "details": []}
        希望对您有帮助！"""
        result = _parse_llm_response(response)
        assert result["summary"]["positive_count"] == 5


class TestSampleData:
    """测试示例数据"""

    def test_sample_data_format(self):
        """测试示例数据格式"""
        sample_path = Path(__file__).parent / "sample_data.json"
        with open(sample_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert len(data) == 20
        for item in data:
            assert "content" in item
            assert "likes" in item
            assert "timestamp" in item
            assert isinstance(item["content"], str)
            assert isinstance(item["likes"], int)


class TestThinkTagStripping:
    """测试 Qwen3.5 思考模式标签过滤"""

    def test_complete_think_block(self):
        """测试完整的 think 块被移除"""
        text = "<think>\n这是思考内容\n</think>\n\n这是正式回答"
        result = _strip_think_tags(text)
        assert "思考内容" not in result
        assert "正式回答" in result

    def test_no_think_block(self):
        """测试无 think 标签的文本不变"""
        text = "这是普通回答"
        result = _strip_think_tags(text)
        assert result == "这是普通回答"

    def test_unclosed_think_tag(self):
        """测试未闭合的 think 标签（生成被截断）"""
        text = "<think>\n正在思考中..."
        result = _strip_think_tags(text)
        assert result == ""

    def test_json_after_think(self):
        """测试 think 标签后的 JSON 解析"""
        response = """<think>
用户想要分析评论情感，我需要返回JSON格式
</think>

```json
{"summary": {"positive_count": 3}, "details": []}
```"""
        result = _parse_llm_response(response)
        assert result["summary"]["positive_count"] == 3

    def test_prompt_contains_no_think(self):
        """测试 prompt 包含 /no_think 指令"""
        comments = ["测试评论"]
        prompt = _build_prompt(comments)
        assert "/no_think" in prompt


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
