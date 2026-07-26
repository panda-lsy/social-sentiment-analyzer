"""点赞预测模块 - 基于随机森林的评论互动量预测"""

import os
import re
import json
import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from .config import RF_MODEL_PATH, FEATURE_COLUMNS

logger = logging.getLogger(__name__)

# 全局模型实例
_rf_model = None


def _get_model():
    """延迟加载随机森林模型"""
    global _rf_model
    if _rf_model is not None:
        return _rf_model

    try:
        import joblib

        if os.path.exists(RF_MODEL_PATH):
            _rf_model = joblib.load(RF_MODEL_PATH)
            logger.info("随机森林模型加载完成: %s", RF_MODEL_PATH)
        else:
            logger.warning("模型文件不存在: %s，将使用默认模型", RF_MODEL_PATH)
            _rf_model = _build_default_model()
        return _rf_model
    except Exception as e:
        logger.error("模型加载失败: %s", e)
        _rf_model = _build_default_model()
        return _rf_model


def _build_default_model():
    """构建默认随机森林模型（当无预训练模型时）"""
    from sklearn.ensemble import RandomForestRegressor

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1,
    )
    logger.info("使用默认随机森林模型（未训练，输出将基于特征启发式估计）")
    return model


# 表情符号正则
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # 表情
    "\U0001F300-\U0001F5FF"  # 符号 & 图片
    "\U0001F680-\U0001F6FF"  # 交通 & 地图
    "\U0001F1E0-\U0001F1FF"  # 旗帜
    "\U00002700-\U000027BF"  # 装饰符号
    "\U0001F900-\U0001F9FF"  # 补充表情
    "]+",
    flags=re.UNICODE,
)


def extract_features(comment: str, timestamp: Optional[str] = None,
                     user_level: Optional[str] = None,
                     sentiment_score: float = 50.0) -> np.ndarray:
    """
    从单条评论提取特征向量

    特征列表:
    0. content_length      - 评论字符长度
    1. has_emoji           - 是否包含表情 (0/1)
    2. has_question        - 是否包含问号 (0/1)
    3. has_exclamation     - 是否包含感叹号 (0/1)
    4. hour_of_day         - 发布小时 (0-23)
    5. day_of_week         - 星期几 (0-6)
    6. sentiment_score     - 情感得分 (0-100)
    7. user_level          - 用户等级 (数字)
    8. content_word_count  - 词数
    9. has_mention         - 是否包含@提及 (0/1)
    """
    content_length = len(comment)
    has_emoji = 1 if EMOJI_PATTERN.search(comment) else 0
    has_question = 1 if "?" in comment or "?" in comment else 0
    has_exclamation = 1 if "!" in comment or "!" in comment else 0
    has_mention = 1 if "@" in comment else 0

    # 词数（中文按字，英文按空格）
    import jieba
    words = list(jieba.cut(comment))
    content_word_count = len([w for w in words if w.strip()])

    # 时间特征
    hour_of_day = 12
    day_of_week = 3
    if timestamp:
        try:
            dt = pd.to_datetime(timestamp)
            hour_of_day = dt.hour
            day_of_week = dt.dayofweek
        except Exception:
            pass

    # 用户等级
    try:
        ul = int(user_level) if user_level else 0
    except (ValueError, TypeError):
        ul = 0

    features = np.array([
        content_length,
        has_emoji,
        has_question,
        has_exclamation,
        hour_of_day,
        day_of_week,
        sentiment_score,
        ul,
        content_word_count,
        has_mention,
    ], dtype=np.float64)

    return features


def predict_likes(comments_data: list[dict]) -> dict:
    """
    批量预测评论点赞量

    Args:
        comments_data: 评论数据列表，每项包含:
            - content: 评论文本
            - timestamp: 发布时间（可选）
            - user_level: 用户等级（可选）
            - sentiment_score: 情感得分（可选，默认50）
            - likes: 实际点赞（可选，用于对比）

    Returns:
        {
            "predictions": [
                {
                    "content": str,
                    "predicted_likes": float,
                    "actual_likes": Optional[float],
                    "confidence": float,
                    "features": dict
                }
            ],
            "summary": {
                "total": int,
                "avg_predicted": float,
                "max_predicted": float,
                "high_engagement_ratio": float
            }
        }
    """
    model = _get_model()

    features_list = []
    valid_indices = []

    for i, item in enumerate(comments_data):
        try:
            feat = extract_features(
                comment=item.get("content", ""),
                timestamp=item.get("timestamp"),
                user_level=item.get("user_level"),
                sentiment_score=item.get("sentiment_score", 50.0),
            )
            features_list.append(feat)
            valid_indices.append(i)
        except Exception as e:
            logger.warning("第 %d 条评论特征提取失败: %s", i, e)

    if not features_list:
        return {
            "predictions": [],
            "summary": {
                "total": 0,
                "avg_predicted": 0,
                "max_predicted": 0,
                "high_engagement_ratio": 0,
            },
        }

    X = np.array(features_list)

    # 如果模型未训练，使用启发式估计
    if not hasattr(model, "estimators_") or not hasattr(model, "feature_importances_"):
        predictions = _heuristic_predict(X)
        confidences = [0.5] * len(predictions)
    else:
        predictions = model.predict(X)
        # 基于树间方差估计置信度
        if hasattr(model, "estimators_"):
            tree_preds = np.array([tree.predict(X) for tree in model.estimators_])
            std = np.std(tree_preds, axis=0)
            confidences = 1 / (1 + std)  # 方差越小置信度越高
            confidences = np.clip(confidences, 0, 1)
        else:
            confidences = [0.7] * len(predictions)

    # 构建结果
    predictions_list = []
    for j, idx in enumerate(valid_indices):
        item = comments_data[idx]
        pred = max(0, float(predictions[j]))
        actual = item.get("likes")
        actual_likes = float(actual) if actual is not None else None

        predictions_list.append({
            "content": item.get("content", "")[:200],
            "predicted_likes": round(pred, 1),
            "actual_likes": actual_likes,
            "confidence": round(float(confidences[j]), 3),
            "features": {
                "content_length": int(X[j][0]),
                "has_emoji": int(X[j][1]),
                "has_question": int(X[j][2]),
                "has_exclamation": int(X[j][3]),
                "hour_of_day": int(X[j][4]),
                "day_of_week": int(X[j][5]),
                "sentiment_score": float(X[j][6]),
                "user_level": int(X[j][7]),
                "word_count": int(X[j][8]),
                "has_mention": int(X[j][9]),
            },
        })

    # 汇总
    all_preds = [p["predicted_likes"] for p in predictions_list]
    high_engagement = sum(1 for p in all_preds if p > 50) / len(all_preds) if all_preds else 0

    # 如果有实际值，计算 MAE
    mae = None
    pairs = [(p["predicted_likes"], p["actual_likes"]) for p in predictions_list if p["actual_likes"] is not None]
    if pairs:
        mae = sum(abs(pred - actual) for pred, actual in pairs) / len(pairs)

    return {
        "predictions": predictions_list,
        "summary": {
            "total": len(predictions_list),
            "avg_predicted": round(float(np.mean(all_preds)), 1) if all_preds else 0,
            "max_predicted": round(float(np.max(all_preds)), 1) if all_preds else 0,
            "high_engagement_ratio": round(high_engagement, 3),
            "mae": round(float(mae), 2) if mae else None,
        },
    }


def _heuristic_predict(X: np.ndarray) -> np.ndarray:
    """启发式点赞估计（模型未训练时）"""
    preds = []
    for row in X:
        score = 0
        # 内容长度（适度长度更受欢迎）
        length = row[0]
        if 10 <= length <= 100:
            score += 15
        elif length > 100:
            score += 10

        # 表情加分
        score += row[1] * 8

        # 感叹号加分（情绪强度）
        score += row[3] * 5

        # 发布时间（晚间和周末更活跃）
        hour = row[4]
        if 18 <= hour <= 23:
            score += 12
        elif 12 <= hour <= 14:
            score += 6

        if row[5] >= 5:  # 周末
            score += 8

        # 情感极性（极端情感更容易获赞）
        sentiment = row[6]
        score += abs(sentiment - 50) * 0.3

        # 用户等级
        score += row[7] * 3

        # @提及
        score += row[9] * 4

        preds.append(max(0, score))

    return np.array(preds)


def train_model(training_data: list[dict]) -> dict:
    """
    用提供的数据训练/更新随机森林模型

    Args:
        training_data: 包含 content, likes, timestamp, user_level, sentiment_score 的数据列表

    Returns:
        {"status": str, "samples": int, "feature_importance": dict}
    """
    from sklearn.ensemble import RandomForestRegressor
    import joblib

    features_list = []
    targets = []

    for item in training_data:
        likes = item.get("likes")
        if likes is None:
            continue
        try:
            feat = extract_features(
                comment=item.get("content", ""),
                timestamp=item.get("timestamp"),
                user_level=item.get("user_level"),
                sentiment_score=item.get("sentiment_score", 50.0),
            )
            features_list.append(feat)
            targets.append(float(likes))
        except Exception:
            continue

    if len(features_list) < 10:
        return {"status": "error", "message": "训练数据不足，至少需要 10 条有效样本"}

    X = np.array(features_list)
    y = np.array(targets)

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)

    # 保存模型
    os.makedirs(os.path.dirname(RF_MODEL_PATH), exist_ok=True)
    joblib.dump(model, RF_MODEL_PATH)

    global _rf_model
    _rf_model = model

    # 特征重要性
    importance = dict(zip(FEATURE_COLUMNS, model.feature_importances_.tolist()))

    return {
        "status": "success",
        "samples": len(features_list),
        "feature_importance": importance,
    }
