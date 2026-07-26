#!/usr/bin/env python3
"""点赞预测入口脚本 - Qoder Skill 调用"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import httpx


def load_comments_data(input_path: str) -> list[dict]:
    """从 CSV/JSON 加载评论数据"""
    path = Path(input_path)
    if not path.exists():
        print(f"错误: 文件不存在 - {input_path}", file=sys.stderr)
        sys.exit(1)

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame(data)
    else:
        print(f"错误: 不支持的文件格式", file=sys.stderr)
        sys.exit(1)

    # 兼容中英文列名
    col_map = {
        "content": "content", "评论内容": "content", "评论": "content",
        "likes": "likes", "点赞数": "likes", "点赞": "likes",
        "timestamp": "timestamp", "时间": "timestamp", "发布时间": "timestamp",
        "user_level": "user_level", "用户等级": "user_level", "等级": "user_level",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    if "content" not in df.columns:
        print("错误: 未找到评论内容列", file=sys.stderr)
        sys.exit(1)

    records = []
    for _, row in df.iterrows():
        record = {"content": str(row.get("content", ""))}
        if "likes" in df.columns and pd.notna(row.get("likes")):
            record["likes"] = float(row["likes"])
        if "timestamp" in df.columns and pd.notna(row.get("timestamp")):
            record["timestamp"] = str(row["timestamp"])
        if "user_level" in df.columns and pd.notna(row.get("user_level")):
            record["user_level"] = str(row["user_level"])
        record["sentiment_score"] = float(row.get("sentiment_score", 50))
        records.append(record)

    return records


def main():
    parser = argparse.ArgumentParser(description="社交媒体评论点赞预测")
    parser.add_argument("--input", "-i", required=True, help="输入文件路径 (CSV/JSON)")
    parser.add_argument("--output", "-o", default="prediction_result.json", help="输出文件路径")
    parser.add_argument("--sentiment", "-s", help="情感分析结果文件（可选，用于注入情感得分）")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="模型服务地址")
    args = parser.parse_args()

    # 加载数据
    comments_data = load_comments_data(args.input)
    print(f"已加载 {len(comments_data)} 条评论数据")

    # 注入情感得分（如果有情感分析结果）
    if args.sentiment:
        sentiment_path = Path(args.sentiment)
        if sentiment_path.exists():
            with open(sentiment_path, "r", encoding="utf-8") as f:
                sentiment_result = json.load(f)
            details = sentiment_result.get("details", [])
            for i, detail in enumerate(details):
                if i < len(comments_data):
                    comments_data[i]["sentiment_score"] = detail.get("score", 50)
            print(f"已注入 {len(details)} 条情感得分")

    # 调用本地服务
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{args.server}/predict",
                json={"comments_data": comments_data},
            )

            if resp.status_code != 200:
                error = resp.json().get("detail", "未知错误")
                print(f"预测失败: {error}", file=sys.stderr)
                sys.exit(1)

            result = resp.json()

    except httpx.ConnectError:
        print(f"错误: 无法连接模型服务 {args.server}", file=sys.stderr)
        print("请先启动服务: cd server && python app.py", file=sys.stderr)
        sys.exit(1)

    # 保存结果
    output_path = Path(args.output)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 打印摘要
    summary = result.get("summary", {})
    print("\n" + "=" * 50)
    print("点赞预测结果摘要")
    print("=" * 50)
    print(f"总评论数:       {summary.get('total', 0)}")
    print(f"平均预测点赞:   {summary.get('avg_predicted', 0)}")
    print(f"最高预测点赞:   {summary.get('max_predicted', 0)}")
    print(f"高互动占比:     {summary.get('high_engagement_ratio', 0):.1%}")
    if summary.get("mae") is not None:
        print(f"平均绝对误差:   {summary.get('mae', 0)}")

    # 打印 Top 5 预测
    predictions = result.get("predictions", [])
    if predictions:
        top5 = sorted(predictions, key=lambda x: x["predicted_likes"], reverse=True)[:5]
        print(f"\nTop 5 高赞预测:")
        for i, p in enumerate(top5, 1):
            content_preview = p["content"][:50] + "..." if len(p["content"]) > 50 else p["content"]
            actual = f" (实际: {p['actual_likes']})" if p.get("actual_likes") is not None else ""
            print(f"  {i}. [{p['predicted_likes']:.0f} 赞]{actual} {content_preview}")

    print(f"\n详细结果已保存至: {args.output}")


if __name__ == "__main__":
    main()
