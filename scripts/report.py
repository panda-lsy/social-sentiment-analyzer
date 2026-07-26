#!/usr/bin/env python3
"""可视化报告生成脚本 - 整合情感分析与点赞预测结果"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")  # 无 GUI 后端
import matplotlib.pyplot as plt
import numpy as np
from jinja2 import Template

# 中文字体支持
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False


def generate_charts(sentiment_data: dict, prediction_data: dict, output_dir: Path) -> dict:
    """生成图表并返回 base64 编码的图片路径"""
    output_dir.mkdir(parents=True, exist_ok=True)
    charts = {}

    # 1. 情感分布饼图
    summary = sentiment_data.get("summary", {})
    labels = ["正面", "负面", "中性"]
    sizes = [
        summary.get("positive", 0),
        summary.get("negative", 0),
        summary.get("neutral", 0),
    ]
    colors = ["#1DC981", "#E8463A", "#A1A1AA"]

    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct="%1.1f%%",
        startangle=90, textprops={"fontsize": 13}
    )
    ax.set_title("情感分布", fontsize=16, fontweight="bold")
    chart_path = output_dir / "sentiment_pie.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    charts["sentiment_pie"] = str(chart_path)

    # 2. 话题频次柱状图
    details = sentiment_data.get("details", [])
    from collections import Counter
    topics = [d.get("topic", "其他") for d in details]
    topic_counts = Counter(topics).most_common(10)

    if topic_counts:
        fig, ax = plt.subplots(figsize=(8, 5))
        topic_names = [t[0] for t in topic_counts]
        topic_values = [t[1] for t in topic_counts]
        bars = ax.barh(topic_names, topic_values, color="#4B3FE3")
        ax.set_xlabel("提及次数", fontsize=12)
        ax.set_title("热门话题 Top 10", fontsize=16, fontweight="bold")
        ax.invert_yaxis()
        for bar, val in zip(bars, topic_values):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    str(val), va="center", fontsize=11)
        chart_path = output_dir / "topics_bar.png"
        fig.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        charts["topics_bar"] = str(chart_path)

    # 3. 情感得分分布直方图
    scores = [d.get("score", 50) for d in details]
    if scores:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(scores, bins=20, color="#6F6FFF", edgecolor="white", alpha=0.8)
        ax.axvline(x=50, color="#E8463A", linestyle="--", label="中性线")
        ax.set_xlabel("情感得分", fontsize=12)
        ax.set_ylabel("评论数", fontsize=12)
        ax.set_title("情感得分分布", fontsize=16, fontweight="bold")
        ax.legend()
        chart_path = output_dir / "score_hist.png"
        fig.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        charts["score_hist"] = str(chart_path)

    # 4. 点赞预测 vs 实际对比图
    predictions = prediction_data.get("predictions", [])
    has_actual = [p for p in predictions if p.get("actual_likes") is not None]

    if has_actual:
        fig, ax = plt.subplots(figsize=(8, 6))
        actual = [p["actual_likes"] for p in has_actual]
        predicted = [p["predicted_likes"] for p in has_actual]
        ax.scatter(actual, predicted, alpha=0.6, color="#4B3FE3", s=50)

        # 理想线
        max_val = max(max(actual), max(predicted)) * 1.1
        ax.plot([0, max_val], [0, max_val], "r--", label="理想预测线")

        ax.set_xlabel("实际点赞数", fontsize=12)
        ax.set_ylabel("预测点赞数", fontsize=12)
        ax.set_title("预测 vs 实际点赞", fontsize=16, fontweight="bold")
        ax.legend()
        chart_path = output_dir / "pred_vs_actual.png"
        fig.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        charts["pred_vs_actual"] = str(chart_path)

    # 5. 特征重要性图
    if predictions:
        feature_names = {
            "content_length": "内容长度",
            "has_emoji": "含表情",
            "has_question": "含问号",
            "has_exclamation": "含感叹号",
            "hour_of_day": "发布小时",
            "day_of_week": "星期几",
            "sentiment_score": "情感得分",
            "user_level": "用户等级",
            "word_count": "词数",
            "has_mention": "含@提及",
        }
        # 从预测结果中统计特征均值
        feature_values = {}
        for p in predictions:
            feats = p.get("features", {})
            for k, v in feats.items():
                if k not in feature_values:
                    feature_values[k] = []
                feature_values[k].append(v)

        # 计算每个特征与预测点赞的相关性
        correlations = {}
        pred_likes = [p["predicted_likes"] for p in predictions]
        for feat_name, feat_vals in feature_values.items():
            if len(feat_vals) == len(pred_likes) and len(set(feat_vals)) > 1:
                corr = np.corrcoef(feat_vals, pred_likes)[0, 1]
                if not np.isnan(corr):
                    correlations[feature_names.get(feat_name, feat_name)] = corr

        if correlations:
            fig, ax = plt.subplots(figsize=(8, 5))
            names = list(correlations.keys())
            values = list(correlations.values())
            colors = ["#1DC981" if v > 0 else "#E8463A" for v in values]
            ax.barh(names, values, color=colors)
            ax.set_xlabel("与点赞量的相关性", fontsize=12)
            ax.set_title("特征与点赞量相关性分析", fontsize=16, fontweight="bold")
            ax.axvline(x=0, color="#52525B", linewidth=0.8)
            chart_path = output_dir / "feature_corr.png"
            fig.savefig(chart_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            charts["feature_corr"] = str(chart_path)

    return charts


REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>社交媒体舆情分析报告</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
            background: #f5f5f7; color: #1d1d1f; line-height: 1.8;
        }
        .container { max-width: 960px; margin: 0 auto; padding: 40px 20px; }
        .header {
            text-align: center; padding: 40px 0; border-bottom: 2px solid #4B3FE3;
            margin-bottom: 40px;
        }
        .header h1 { font-size: 28px; color: #4B3FE3; margin-bottom: 8px; }
        .header .meta { color: #86868b; font-size: 14px; }
        .section {
            background: #fff; border-radius: 12px; padding: 32px;
            margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        }
        .section h2 {
            font-size: 20px; color: #1d1d1f; margin-bottom: 20px;
            padding-bottom: 12px; border-bottom: 1px solid #e5e5e7;
        }
        .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }
        .metric {
            text-align: center; padding: 20px; background: #f5f5f7;
            border-radius: 10px;
        }
        .metric .value { font-size: 28px; font-weight: 700; color: #4B3FE3; }
        .metric .label { font-size: 13px; color: #86868b; margin-top: 4px; }
        .metric.positive .value { color: #1DC981; }
        .metric.negative .value { color: #E8463A; }
        .metric.neutral .value { color: #86868b; }
        .chart { text-align: center; margin: 20px 0; }
        .chart img { max-width: 100%; border-radius: 8px; }
        .tags { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
        .tag {
            padding: 4px 14px; background: #E5EAFF; color: #4B3FE3;
            border-radius: 20px; font-size: 13px; font-weight: 500;
        }
        table { width: 100%; border-collapse: collapse; margin-top: 16px; }
        th, td { padding: 10px 14px; text-align: left; border-bottom: 1px solid #e5e5e7; }
        th { background: #f5f5f7; font-weight: 600; font-size: 13px; color: #86868b; }
        td { font-size: 14px; }
        .sentiment-badge {
            display: inline-block; padding: 2px 10px; border-radius: 12px;
            font-size: 12px; font-weight: 600;
        }
        .sentiment-正面 { background: #d4f4e9; color: #1a7a4f; }
        .sentiment-负面 { background: #fce4e4; color: #c42b1a; }
        .sentiment-中性 { background: #f0f0f2; color: #52525b; }
        .summary-text { font-size: 15px; color: #3a3a3c; margin-bottom: 16px; }
        .footer { text-align: center; padding: 24px; color: #86868b; font-size: 13px; }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>社交媒体舆情分析报告</h1>
        <div class="meta">生成时间: {{ generated_at }} | Social Sentiment Analyzer v1.0</div>
    </div>

    <!-- 概览 -->
    <div class="section">
        <h2>数据概览</h2>
        <div class="metrics">
            <div class="metric">
                <div class="value">{{ sentiment_summary.total }}</div>
                <div class="label">总评论数</div>
            </div>
            <div class="metric positive">
                <div class="value">{{ sentiment_summary.positive }}</div>
                <div class="label">正面评论</div>
            </div>
            <div class="metric negative">
                <div class="value">{{ sentiment_summary.negative }}</div>
                <div class="label">负面评论</div>
            </div>
            <div class="metric neutral">
                <div class="value">{{ sentiment_summary.neutral }}</div>
                <div class="label">中性评论</div>
            </div>
        </div>
        <div class="tags">
            {% for topic in sentiment_summary.top_topics %}
            <span class="tag">{{ topic }}</span>
            {% endfor %}
        </div>
        <p class="summary-text" style="margin-top: 16px;">
            <strong>整体情感倾向：</strong>{{ sentiment_summary.overall_sentiment }}
        </p>
    </div>

    <!-- 情感分布图 -->
    {% if charts.sentiment_pie %}
    <div class="section">
        <h2>情感分布</h2>
        <div class="chart"><img src="{{ charts.sentiment_pie }}" alt="情感分布"></div>
    </div>
    {% endif %}

    <!-- 话题分析 -->
    {% if charts.topics_bar %}
    <div class="section">
        <h2>热门话题分析</h2>
        <div class="chart"><img src="{{ charts.topics_bar }}" alt="话题频次"></div>
    </div>
    {% endif %}

    <!-- 情感得分分布 -->
    {% if charts.score_hist %}
    <div class="section">
        <h2>情感得分分布</h2>
        <div class="chart"><img src="{{ charts.score_hist }}" alt="得分分布"></div>
    </div>
    {% endif %}

    <!-- 点赞预测 -->
    <div class="section">
        <h2>点赞预测分析</h2>
        <div class="metrics">
            <div class="metric">
                <div class="value">{{ prediction_summary.avg_predicted }}</div>
                <div class="label">平均预测点赞</div>
            </div>
            <div class="metric">
                <div class="value">{{ prediction_summary.max_predicted }}</div>
                <div class="label">最高预测点赞</div>
            </div>
            <div class="metric">
                <div class="value">{{ (prediction_summary.high_engagement_ratio * 100) | round(1) }}%</div>
                <div class="label">高互动占比</div>
            </div>
            <div class="metric">
                <div class="value">{{ prediction_summary.mae if prediction_summary.mae else 'N/A' }}</div>
                <div class="label">平均误差</div>
            </div>
        </div>
    </div>

    <!-- 预测 vs 实际 -->
    {% if charts.pred_vs_actual %}
    <div class="section">
        <h2>预测准确度分析</h2>
        <div class="chart"><img src="{{ charts.pred_vs_actual }}" alt="预测对比"></div>
    </div>
    {% endif %}

    <!-- 特征相关性 -->
    {% if charts.feature_corr %}
    <div class="section">
        <h2>特征与点赞量相关性</h2>
        <div class="chart"><img src="{{ charts.feature_corr }}" alt="特征相关性"></div>
    </div>
    {% endif %}

    <!-- 评论详情表 -->
    <div class="section">
        <h2>评论分析详情</h2>
        <table>
            <thead>
                <tr>
                    <th>#</th>
                    <th>评论内容</th>
                    <th>情感</th>
                    <th>得分</th>
                    <th>话题</th>
                    <th>预测点赞</th>
                </tr>
            </thead>
            <tbody>
                {% for item in combined_details %}
                <tr>
                    <td>{{ loop.index }}</td>
                    <td>{{ item.content[:60] }}{% if item.content|length > 60 %}...{% endif %}</td>
                    <td><span class="sentiment-badge sentiment-{{ item.sentiment }}">{{ item.sentiment }}</span></td>
                    <td>{{ item.score }}</td>
                    <td>{{ item.topic }}</td>
                    <td>{{ item.predicted_likes }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>

    <div class="footer">
        <p>Powered by OpenVINO + Qwen2.5 + RandomForest | 所有数据在本地处理</p>
    </div>
</div>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(description="生成舆情分析可视化报告")
    parser.add_argument("--sentiment", "-s", required=True, help="情感分析结果 JSON")
    parser.add_argument("--prediction", "-p", required=True, help="点赞预测结果 JSON")
    parser.add_argument("--output", "-o", default="report.html", help="输出 HTML 报告路径")
    args = parser.parse_args()

    # 加载数据
    sentiment_path = Path(args.sentiment)
    prediction_path = Path(args.prediction)

    if not sentiment_path.exists():
        print(f"错误: 情感分析结果文件不存在 - {args.sentiment}", file=sys.stderr)
        sys.exit(1)
    if not prediction_path.exists():
        print(f"错误: 点赞预测结果文件不存在 - {args.prediction}", file=sys.stderr)
        sys.exit(1)

    with open(sentiment_path, "r", encoding="utf-8") as f:
        sentiment_data = json.load(f)
    with open(prediction_path, "r", encoding="utf-8") as f:
        prediction_data = json.load(f)

    print("正在生成图表...")
    output_dir = Path(args.output).parent / "charts"
    charts = generate_charts(sentiment_data, prediction_data, output_dir)

    # 合并详情数据
    sentiment_details = sentiment_data.get("details", [])
    prediction_list = prediction_data.get("predictions", [])

    combined = []
    for i in range(max(len(sentiment_details), len(prediction_list))):
        item = {}
        if i < len(sentiment_details):
            item.update(sentiment_details[i])
        if i < len(prediction_list):
            item["predicted_likes"] = prediction_list[i].get("predicted_likes", 0)
        if "content" not in item:
            item["content"] = ""
        if "sentiment" not in item:
            item["sentiment"] = "中性"
        if "score" not in item:
            item["score"] = 50
        if "topic" not in item:
            item["topic"] = "其他"
        if "predicted_likes" not in item:
            item["predicted_likes"] = 0
        combined.append(item)

    # 渲染报告
    print("正在渲染报告...")
    template = Template(REPORT_TEMPLATE)
    html = template.render(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        sentiment_summary=sentiment_data.get("summary", {}),
        prediction_summary=prediction_data.get("summary", {}),
        charts=charts,
        combined_details=combined[:100],  # 限制表格行数
    )

    output_path = Path(args.output)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n报告已生成: {args.output}")
    print(f"图表目录: {output_dir}")


if __name__ == "__main__":
    main()
