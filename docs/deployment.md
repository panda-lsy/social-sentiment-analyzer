# 部署指南

## 环境要求

| 项目 | 最低要求 | 推荐 |
|------|---------|------|
| 操作系统 | Windows 10 / Ubuntu 20.04 | Windows 11 / Ubuntu 22.04 |
| Python | 3.10+ | 3.11+ |
| CPU | Intel 10 代+ | Intel 12 代+ (含 NPU) |
| 内存 | 8GB | 16GB+ |
| 磁盘 | 8GB 可用空间 | 16GB+ (SSD) |
| GPU | 无需 | Intel Arc / NPU |

## 安装步骤

### 1. 克隆项目

```bash
git clone <your-repo-url> social-sentiment-analyzer
cd social-sentiment-analyzer
```

### 2. 创建虚拟环境

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/macOS
python -m venv .venv
source .venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 部署模型

```bash
python scripts/setup_models.py
```

此脚本会自动完成：
- 下载 Qwen3.5-4B 模型
- 使用 OpenVINO 导出为 INT4 量化格式
- 生成默认随机森林点赞预测模型

**模型文件说明：**

| 模型 | 路径 | 大小 | 说明 |
|------|------|------|------|
| Qwen3.5-4B | `models/qwen3.5-4b-int4-ov/` | ~2.5GB | OpenVINO IR INT4 量化 |
| 随机森林 | `models/rf_like_predictor.pkl` | ~50KB | scikit-learn 模型 |

### 5. 启动服务

```bash
python server/app.py
```

启动后可访问：
- API 文档: http://127.0.0.1:8000/docs
- 健康检查: http://127.0.0.1:8000/health

### 6. 验证服务

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 情感分析测试
curl -X POST http://127.0.0.1:8000/sentiment \
  -H "Content-Type: application/json" \
  -d '{"comments": ["这个产品真好用！", "质量太差了"]}'

# 点赞预测测试
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"comments_data": [{"content": "太好用了！", "timestamp": "2025-03-30 19:00"}]}'
```

## OpenVINO 设备配置

默认使用 CPU 推理。如需使用 GPU 或 NPU：

```bash
# 使用 GPU
set OPENVINO_DEVICE=GPU  # Windows
export OPENVINO_DEVICE=GPU  # Linux

# 使用 NPU
set OPENVINO_DEVICE=NPU  # Windows
export OPENVINO_DEVICE=NPU  # Linux
```

## 在 Qoder 中安装 Skill

### 方法一：用户级 Skill（全局可用）

```bash
# 创建 Skill 目录
mkdir -p ~/.qoder/skills/social-sentiment-analyzer

# 复制文件
cp SKILL.md ~/.qoder/skills/social-sentiment-analyzer/
cp -r scripts/ ~/.qoder/skills/social-sentiment-analyzer/
```

### 方法二：项目级 Skill（仅当前项目）

```bash
mkdir -p .qoder/skills/social-sentiment-analyzer
cp SKILL.md .qoder/skills/social-sentiment-analyzer/
cp -r scripts/ .qoder/skills/social-sentiment-analyzer/
```

安装后在 Qoder 中验证：
```
/skills
```
应显示 `social-sentiment-analyzer`。

## 使用流程

### 完整分析流程

```bash
# 1. 情感分析
python scripts/analyze.py -i tests/sample_data.json -o sentiment_result.json

# 2. 点赞预测（注入情感得分）
python scripts/predict.py -i tests/sample_data.json -o prediction_result.json --sentiment sentiment_result.json

# 3. 生成报告
python scripts/report.py -s sentiment_result.json -p prediction_result.json -o report.html
```

### 在 Qoder 中使用

将评论数据保存为 CSV/JSON 后，对 Qoder 说：

> "用 social-sentiment-analyzer 分析这份评论数据"

Qoder 会自动调用 Skill 脚本完成分析。

## 故障排查

### 模型加载失败

```
OSError: Cannot find model files
```

**解决方案：** 确认 `models/` 目录下有正确的模型文件，或重新运行 `python scripts/setup_models.py`。

### 端口被占用

```
Address already in use: port 8000
```

**解决方案：** 修改 `server/config.py` 中的 `PORT` 值，或终止占用进程。

### OpenVINO 设备不可用

```
RuntimeError: No available devices
```

**解决方案：** 确认 OpenVINO 已正确安装，使用 `python -c "from openvino import Core; print(Core().available_devices)"` 查看可用设备。

### 中文显示乱码（图表）

**解决方案：** 确认系统安装了中文字体。Windows 通常自带 SimHei/Microsoft YaHei；Linux 需安装 `fonts-noto-cjk`。

### 内存不足

**解决方案：** 使用 INT4 量化的 Qwen3.5-4B 需约 3GB 内存。如内存不足，可改用 Qwen3.5-0.8B（需修改 `config.py` 中模型 ID 为 `Qwen/Qwen3.5-0.8B`）。
