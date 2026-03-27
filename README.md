# YouTube Finance Daily Summarizer

自动抓取 YouTube 财经频道视频，AI 转录、总结并生成每日财经简报视频。

## 功能

- 从多个 YouTube 财经频道抓取当日视频（RSS + yt-dlp）
- 使用 faster-whisper 进行语音转录（支持 GPU 加速）
- 多 LLM 后端摘要生成（Ollama / Claude / OpenAI，自动降级）
- TTS 语音合成（GPT-SoVITS / edge-tts / CosyVoice）
- 自动生成视频（FFmpeg 合成）
- 可选上传到 YouTube

## 项目结构

```
├── main.py                  # 主入口，异步 pipeline
├── config.yaml              # 配置文件（频道、模型、TTS 等）
├── requirements.txt         # Python 依赖
├── setup.sh                 # 一键环境搭建
├── run.sh                   # 一键运行（自动激活 venv + 设置 CUDA）
├── core/
│   ├── types.py             # 数据类型定义（VideoInfo 等）
│   ├── http_client.py       # 异步 HTTP 客户端（代理 + 重试）
│   └── retry.py             # 重试装饰器（指数退避）
├── modules/
│   ├── fetcher.py           # YouTube 视频抓取（RSS + yt-dlp）
│   ├── transcriber.py       # 音频转录（faster-whisper）
│   ├── summarizer.py        # AI 摘要生成
│   ├── video_gen.py         # TTS + 视频合成
│   └── uploader.py          # YouTube 上传
├── providers/llm/
│   ├── base.py              # LLM 基类
│   ├── chain.py             # LLM 降级链（Ollama → Claude → OpenAI）
│   ├── ollama.py            # Ollama 本地推理
│   ├── claude.py            # Anthropic Claude
│   └── openai_provider.py   # OpenAI / 兼容 API
└── tests/
    └── test_pipeline_mock.py  # Mock 测试（全流程）
```

## 环境要求

| 依赖 | 版本 | 用途 |
|------|------|------|
| Python | 3.10+ | 运行环境 |
| FFmpeg | 任意 | 音频提取 + 视频合成 |
| Ollama | 任意 | 本地 LLM 推理 |
| NVIDIA GPU（可选） | CUDA 12.x 驱动 | 加速 whisper 转录 |

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/<your-username>/youtube-finance-daily.git
cd youtube-finance-daily
```

### 2. 安装系统依赖

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install -y python3.12-venv ffmpeg fonts-noto-cjk

# 安装 Ollama
curl -fsSL https://ollama.com/install.sh | sh
```

### 3. 一键搭建环境

```bash
chmod +x setup.sh run.sh
./setup.sh           # GPU 模式（安装 CUDA 运行时库）
# 或
./setup.sh --cpu     # CPU 模式（跳过 NVIDIA 包）
```

`setup.sh` 会自动完成以下步骤：
- 创建 Python 虚拟环境 (`venv/`)
- 安装所有 Python 依赖（含 CUDA 运行时库）
- 检查系统依赖（FFmpeg、GPU、Ollama、CJK 字体）
- 运行测试验证环境

### 4. 拉取 LLM 模型

```bash
ollama pull qwen3.5:9b
```

### 5. 运行

```bash
./run.sh                  # 完整流程
./run.sh --fetch-only     # 只抓取视频列表
./run.sh --summary-only   # 只生成摘要（跳过视频）
./run.sh --dry-run        # 预览模式
./run.sh --health-check   # 检查后端连接
```

## 配置说明

编辑 `config.yaml`：

### 频道配置

```yaml
channels:
- name: 频道名称
  url: https://www.youtube.com/@channel_handle
  channel_id: ''   # 留空，首次运行自动解析
```

### 转录配置

```yaml
transcription:
  device: cuda          # cuda（GPU）或 cpu
  compute_type: float16 # GPU: float16 / int8_float16 ; CPU: int8 / int8_float32
  model: large-v3       # tiny / base / small / medium / large-v3
```

> GPU 模式需要 NVIDIA 驱动（CUDA 12.x）。`setup.sh` 会通过 pip 安装 CUDA 运行时库（cublas、cudnn），无需安装完整 CUDA Toolkit。

### LLM 配置

```yaml
summarization:
  backends:
  - type: ollama
    enabled: true
    model: qwen3.5:9b
    base_url: http://localhost:11434
  - type: claude          # 需要 ANTHROPIC_API_KEY 环境变量
    enabled: false
    model: claude-sonnet-4-20250514
  - type: openai          # 需要 OPENAI_API_KEY 环境变量
    enabled: false
    model: gpt-4o
```

多个后端按顺序尝试，前一个失败自动降级到下一个。

### TTS 配置

```yaml
tts:
  provider: edge-tts      # edge-tts（免费）/ gpt-sovits（本地）/ cosyvoice
  voice: zh-CN-YunxiNeural
```

### 网络代理

```yaml
network:
  proxy: 'socks5://127.0.0.1:1080'   # 留空则不使用代理
```

或通过环境变量：`export HTTPS_PROXY=socks5://127.0.0.1:1080`

## 定时任务

每天 18:00 自动运行：

```bash
(crontab -l 2>/dev/null; echo "0 18 * * * cd $(pwd) && ./run.sh >> output/cron.log 2>&1") | crontab -
```

## 测试

```bash
source venv/bin/activate
python -m pytest tests/ -v
```

## YouTube 上传（可选）

1. 在 [Google Cloud Console](https://console.cloud.google.com/) 创建项目
2. 启用 YouTube Data API v3
3. 创建 OAuth 2.0 凭证，下载 `client_secrets.json` 到项目根目录
4. 在 `config.yaml` 中设置 `upload.enabled: true`
