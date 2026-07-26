"""FastAPI 主应用 - 本地模型服务"""

import os
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, UploadFile, HTTPException, Body
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .config import HOST, PORT, DEVICE
from .sentiment import analyze_sentiment
from .predictor import predict_likes, train_model

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Social Sentiment Analyzer",
    description="本地社交媒体舆情分析服务 (OpenVINO + Qwen3.5-4B + RandomForest)",
    version="1.0.0",
)

# CORS（允许 Qoder 本地调用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========== 数据模型 ==========

class CommentData(BaseModel):
    content: str
    likes: Optional[float] = None
    timestamp: Optional[str] = None
    user_level: Optional[str] = None
    sentiment_score: Optional[float] = None


class SentimentRequest(BaseModel):
    comments: list[str]


class PredictRequest(BaseModel):
    comments_data: list[dict]


class TrainRequest(BaseModel):
    training_data: list[dict]


# ========== 健康检查 ==========

@app.get("/")
async def root():
    return {
        "service": "Social Sentiment Analyzer",
        "version": "1.0.0",
        "device": DEVICE,
        "endpoints": [
            "/health",
            "/sentiment",
            "/predict",
            "/train",
            "/analyze_file",
            "/report",
        ],
    }


@app.get("/health")
async def health():
    """健康检查"""
    return {"status": "ok", "device": DEVICE}


# ========== 情感分析 ==========

@app.post("/sentiment")
async def sentiment_analysis(request: SentimentRequest):
    """
    情感分析接口
    输入评论文本列表，返回情感分析结果
    """
    if not request.comments:
        raise HTTPException(status_code=400, detail="评论列表不能为空")

    if len(request.comments) > 1000:
        raise HTTPException(status_code=400, detail="单次分析不超过 1000 条评论")

    try:
        result = analyze_sentiment(request.comments)
        return result
    except Exception as e:
        logger.error("情感分析失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ========== 点赞预测 ==========

@app.post("/predict")
async def predict_likes_api(request: PredictRequest):
    """
    点赞预测接口
    输入评论数据列表，返回预测点赞量
    """
    if not request.comments_data:
        raise HTTPException(status_code=400, detail="评论数据不能为空")

    try:
        result = predict_likes(request.comments_data)
        return result
    except Exception as e:
        logger.error("点赞预测失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ========== 模型训练 ==========

@app.post("/train")
async def train_model_api(request: TrainRequest):
    """
    用提供的数据训练随机森林模型
    """
    try:
        result = train_model(request.training_data)
        return result
    except Exception as e:
        logger.error("模型训练失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ========== 文件分析 ==========

@app.post("/analyze_file")
async def analyze_file(file: UploadFile = File(...)):
    """
    上传 CSV/JSON 文件进行分析（情感 + 预测）
    """
    content = await file.read()
    filename = file.filename.lower()

    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(pd.io.common.BytesIO(content))
        elif filename.endswith(".json"):
            data = json.loads(content)
            df = pd.DataFrame(data)
        else:
            raise HTTPException(status_code=400, detail="仅支持 CSV/JSON 格式")

        # 兼容中英文列名
        col_map = {
            "content": "content", "评论内容": "content", "评论": "content",
            "likes": "likes", "点赞数": "likes", "点赞": "likes",
            "timestamp": "timestamp", "时间": "timestamp", "发布时间": "timestamp",
            "user_level": "user_level", "用户等级": "user_level", "等级": "user_level",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

        if "content" not in df.columns:
            raise HTTPException(status_code=400, detail="数据需包含 content/评论内容 列")

        comments = df["content"].dropna().astype(str).tolist()

        # 情感分析
        sentiment_result = analyze_sentiment(comments)

        # 将情感得分注入预测数据
        comments_data = []
        for i, row in df.iterrows():
            sentiment_score = 50.0
            if i < len(sentiment_result.get("details", [])):
                sentiment_score = sentiment_result["details"][i].get("score", 50)

            comments_data.append({
                "content": str(row.get("content", "")),
                "likes": float(row["likes"]) if "likes" in row and pd.notna(row.get("likes")) else None,
                "timestamp": str(row.get("timestamp", "")) if "timestamp" in row else None,
                "user_level": str(row.get("user_level", "")) if "user_level" in row else None,
                "sentiment_score": sentiment_score,
            })

        # 点赞预测
        prediction_result = predict_likes(comments_data)

        return {
            "sentiment": sentiment_result,
            "prediction": prediction_result,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("文件分析失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ========== 启动 ==========

def main():
    import uvicorn

    logger.info("=" * 60)
    logger.info("Social Sentiment Analyzer v1.0.0")
    logger.info("OpenVINO Device: %s", DEVICE)
    logger.info("Server: http://%s:%d", HOST, PORT)
    logger.info("=" * 60)

    uvicorn.run(
        "server.app:app",
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
