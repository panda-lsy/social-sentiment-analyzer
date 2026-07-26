#!/usr/bin/env python3
"""模型下载与 OpenVINO 量化脚本"""

import os
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def setup_qwen_model():
    """下载 Qwen3.5-4B 并转换为 OpenVINO IR 格式"""
    model_dir = MODELS_DIR / "qwen3.5-4b-int4-ov"
    model_dir.mkdir(parents=True, exist_ok=True)

    if (model_dir / "openvino_model.xml").exists():
        logger.info("Qwen3.5-4B 模型已存在，跳过下载")
        return str(model_dir)

    logger.info("开始下载并转换 Qwen3.5-4B → OpenVINO IR (INT4)...")

    try:
        from optimum.intel import OVModelForCausalLM
        from transformers import AutoTokenizer

        # 优先从 ModelScope 下载（国内更快）
        model_id = "Qwen/Qwen3.5-4B"

        # 尝试设置 ModelScope 作为下载源
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        logger.info("正在导出模型为 OpenVINO 格式（首次需要下载 ~8GB 原始权重）...")
        model = OVModelForCausalLM.from_pretrained(
            model_id,
            export=True,
            trust_remote_code=True,
            load_in_4bit=True,  # INT4 量化，约 2.5GB
            compile=False,
        )

        logger.info("保存模型到 %s...", model_dir)
        model.save_pretrained(str(model_dir))

        logger.info("保存 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        tokenizer.save_pretrained(str(model_dir))

        logger.info("Qwen3.5-4B 模型准备完成!")
        return str(model_dir)

    except ImportError:
        logger.error("缺少依赖库，请先安装: pip install optimum-intel openvino transformers")
        sys.exit(1)
    except Exception as e:
        logger.error("模型下载失败: %s", e)
        logger.info("你可以手动从 ModelScope 下载:")
        logger.info("  modelscope download --model Qwen/Qwen3.5-4B --local_dir %s", model_dir)
        logger.info("然后运行本脚本重新导出 OpenVINO IR")
        sys.exit(1)


def setup_rf_model():
    """生成默认随机森林模型并保存"""
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    import joblib

    model_path = MODELS_DIR / "rf_like_predictor.pkl"

    if model_path.exists():
        logger.info("随机森林模型已存在，跳过")
        return str(model_path)

    logger.info("正在生成默认随机森林模型...")

    # 生成模拟训练数据（基于经验规则）
    # 特征: content_length, has_emoji, has_question, has_exclamation,
    #        hour_of_day, day_of_week, sentiment_score, user_level, word_count, has_mention
    np.random.seed(42)
    n_samples = 2000

    X = np.zeros((n_samples, 10))
    # 内容长度: 5-300
    X[:, 0] = np.random.randint(5, 300, n_samples)
    # 表情: 30% 有
    X[:, 1] = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    # 问号: 20% 有
    X[:, 2] = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
    # 感叹号: 25% 有
    X[:, 3] = np.random.choice([0, 1], n_samples, p=[0.75, 0.25])
    # 小时: 正态分布，均值 18（晚间高峰）
    X[:, 4] = np.clip(np.random.normal(16, 5, n_samples), 0, 23)
    # 星期: 均匀分布
    X[:, 5] = np.random.randint(0, 7, n_samples)
    # 情感得分: 正态分布，均值 60（偏正面）
    X[:, 6] = np.clip(np.random.normal(60, 25, n_samples), 0, 100)
    # 用户等级: 0-5
    X[:, 7] = np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.4, 0.25, 0.15, 0.1, 0.07, 0.03])
    # 词数: 3-80
    X[:, 8] = np.random.randint(3, 80, n_samples)
    # @提及: 15% 有
    X[:, 9] = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])

    # 生成目标值（基于特征的经验公式 + 噪声）
    y = np.zeros(n_samples)
    for i in range(n_samples):
        score = 5  # 基础值
        score += min(X[i, 0], 100) * 0.1  # 长度
        score += X[i, 1] * 8  # 表情
        score += X[i, 3] * 5  # 感叹号
        if 18 <= X[i, 4] <= 23:
            score += 12
        elif 12 <= X[i, 4] <= 14:
            score += 6
        if X[i, 5] >= 5:
            score += 8
        score += abs(X[i, 6] - 50) * 0.3  # 情感极性
        score += X[i, 7] * 3  # 用户等级
        score += X[i, 9] * 4  # @提及
        y[i] = max(0, score + np.random.normal(0, 5))

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)

    joblib.dump(model, model_path)
    logger.info("随机森林模型已保存: %s", model_path)
    logger.info("训练样本: %d, 特征数: 10", n_samples)

    return str(model_path)


def main():
    print("=" * 60)
    print("Social Sentiment Analyzer - 模型部署脚本")
    print("=" * 60)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1/2] 部署 Qwen2.5-7B (OpenVINO INT4)...")
    qwen_path = setup_qwen_model()

    print("\n[2/2] 部署随机森林点赞预测模型...")
    rf_path = setup_rf_model()

    print("\n" + "=" * 60)
    print("模型部署完成!")
    print(f"  Qwen2.5:  {qwen_path}")
    print(f"  RF Model: {rf_path}")
    print("\n下一步: 启动服务")
    print("  cd server && python app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
