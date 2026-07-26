"""配置文件 - 模型路径与服务参数"""

import os
from pathlib import Path

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent

# 模型目录
MODELS_DIR = BASE_DIR / "models"

# Qwen3.5-4B 模型路径（OpenVINO IR 格式）
LLM_MODEL_PATH = str(MODELS_DIR / "qwen3.5-4b-int4-ov")
LLM_MODEL_ID = "Qwen/Qwen3.5-4B"

# 随机森林模型路径
RF_MODEL_PATH = str(MODELS_DIR / "rf_like_predictor.pkl")

# 服务配置
HOST = "127.0.0.1"
PORT = 8000

# OpenVINO 设备选择: CPU / GPU / NPU
DEVICE = os.environ.get("OPENVINO_DEVICE", "CPU")

# LLM 推理参数（Qwen3.5 非思考模式推荐值）
LLM_MAX_NEW_TOKENS = 2048
LLM_TEMPERATURE = 0.7
LLM_TOP_P = 0.8
LLM_TOP_K = 20
LLM_PRESENCE_PENALTY = 1.5

# 情感分析批次大小（每批送入 LLM 的评论数）
BATCH_SIZE = 10

# 点赞预测特征列
FEATURE_COLUMNS = [
    "content_length",
    "has_emoji",
    "has_question",
    "has_exclamation",
    "hour_of_day",
    "day_of_week",
    "sentiment_score",
    "user_level",
    "content_word_count",
    "has_mention",
]
