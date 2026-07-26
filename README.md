# Social Sentiment Analyzer Skill

面向生产力级 AI Agent 工具（Qoder）的本地社交媒体舆情分析技能。

## 核心能力

- **情感分析**：基于本地 Qwen3.5-4B（OpenVINO 量化）对评论数据做情感极性、话题提取、评论分类
- **点赞预测**：本地随机森林模型预测评论互动量，为内容策略提供数据支持
- **可视化报告**：自动生成包含图表的分析报告，支持 HTML/SVG 格式输出
- **隐私优先**：所有推理纯本地运行（Localhost），数据不出机

## 技术架构

```
Qoder Agent ──调用──> SKILL.md ──HTTP──> FastAPI Server (localhost:8000)
                                              ├── /sentiment  (Qwen3.5-4B + OpenVINO)
                                              ├── /predict    (RandomForest)
                                              └── /report     (可视化生成)
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载并量化模型

```bash
python scripts/setup_models.py
```

### 3. 启动本地服务

```bash
python server/app.py
```

### 4. 在 Qoder 中使用

将 `SKILL.md` 及 `scripts/` 目录复制到 `~/.qoder/skills/social-sentiment-analyzer/`，然后对 Qoder 说：

> "分析这份评论数据的情感倾向和高赞特征"

## 项目结构

```
social-sentiment-analyzer/
├── SKILL.md                  # Qoder 技能描述
├── requirements.txt          # Python 依赖
├── server/                   # 本地模型服务
│   ├── app.py                # FastAPI 主应用
│   ├── sentiment.py          # 情感分析（OpenVINO + Qwen2.5）
│   ├── predictor.py          # 点赞预测（随机森林）
│   └── config.py             # 配置
├── scripts/                  # Skill 调用脚本
│   ├── analyze.py            # 情感分析入口
│   ├── predict.py            # 点赞预测入口
│   ├── report.py             # 报告生成
│   └── setup_models.py       # 模型下载与量化
├── models/                   # 模型存放
├── templates/                # 报告模板
├── tests/                    # 测试用例
└── docs/                     # 部署文档
```

## 硬件要求

- CPU: Intel 12 代+（推荐 NPU 加速）
- RAM: 8GB+
- 磁盘: 5GB（模型文件）

## 技术栈

| 组件 | 技术 |
|------|------|
| LLM | Qwen3.5-4B (Qwen/Qwen3.5-4B) |
| 推理框架 | OpenVINO 2024.x |
| ML 模型 | scikit-learn RandomForest |
| 服务框架 | FastAPI + Uvicorn |
| 可视化 | matplotlib + Jinja2 |
