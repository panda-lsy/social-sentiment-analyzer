#!/usr/bin/env python3
"""情感分析入口脚本 - Qoder Skill 调用"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import httpx


def load_comments(input_path: str) -> list[str]:
    """从 CSV/JSON 加载评论文本"""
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
        print(f"错误: 不支持的文件格式 - {path.suffix}", file=sys.stderr)
        sys.exit(1)

    # 兼容中英文列名
    for col in ["content", "评论内容", "评论", "text"]:
        if col in df.columns:
            return df[col].dropna().astype(str).tolist()

    print("错误: 未找到评论内容列 (content/评论内容/评论/text)", file=sys.stderr)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="社交媒体评论情感分析")
    parser.add_argument("--input", "-i", required=True, help="输入文件路径 (CSV/JSON)")
    parser.add_argument("--output", "-o", default="sentiment_result.json", help="输出文件路径")
    parser.add_argument("--server", "-s", default="http://127.0.0.1:8000", help="模型服务地址")
    args = parser.parse_args()

    # 加载数据
    comments = load_comments(args.input)
    print(f"已加载 {len(comments)} 条评论")

    # 调用本地服务
    try:
        with httpx.Client(timeout=300.0) as client:
            # 健康检查
            resp = client.get(f"{args.server}/health")
            if resp.status_code != 200:
                print(f"错误: 模型服务不可用 - {resp.status_code}", file=sys.stderr)
                sys.exit(1)

            print(f"模型服务连接成功，正在分析 (设备: {resp.json().get('device', 'unknown')})...")

            # 情感分析
            resp = client.post(
                f"{args.server}/sentiment",
                json={"comments": comments},
            )

            if resp.status_code != 200:
                error = resp.json().get("detail", "未知错误")
                print(f"分析失败: {error}", file=sys.stderr)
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
    print("情感分析结果摘要")
    print("=" * 50)
    print(f"总评论数:   {summary.get('total', 0)}")
    print(f"正面:       {summary.get('positive', 0)}")
    print(f"负面:       {summary.get('negative', 0)}")
    print(f"中性:       {summary.get('neutral', 0)}")
    print(f"热门话题:   {', '.join(summary.get('top_topics', []))}")
    print(f"整体倾向:   {summary.get('overall_sentiment', '未知')}")
    print(f"\n详细结果已保存至: {args.output}")


if __name__ == "__main__":
    main()
