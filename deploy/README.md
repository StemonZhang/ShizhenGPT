# ShizhenGPT-7B-VL 生产化部署包（API 化）

一套可直接落地的部署脚手架：**vLLM 推理引擎 + FastAPI 网关 + 客户端示例 + 运维配置**。
面向"第一次部署大模型"的同学：照第 1 章顺序敲命令即可跑通。

```
客户端 / 中医系统
      │  HTTPS :443
      ▼
  Nginx（TLS、限流、鉴权透传）
      │  HTTP :8080
      ▼
  FastAPI 网关（鉴权、图片规范化、提示词模板、JSON 校验、审计日志、指标）
      │  HTTP :8000（仅本机）
      ▼
  vLLM（Qwen2.5-VL 架构，OpenAI 兼容 /v1/chat/completions）
```

## 0. 为什么是这套架构

| 层 | 选型 | 理由 |
|---|---|---|
| 推理引擎 | vLLM ≥ 0.8.5 | ShizhenGPT-7B-VL 的 config 是 `Qwen2_5_VLForConditionalGeneration`，vLLM 原生支持；自带 OpenAI 兼容接口、连续批处理、PagedAttention |
| 网关 | FastAPI + httpx | 中医业务需要的"任务模板/免责声明/图片裁剪/审计"不适合塞进推理引擎 |
| 反向代理 | Nginx | TLS、IP 白名单、按 key 限流、请求体上限（防大图打爆显存） |
| 监控 | Prometheus + Grafana | vLLM 自带 `/metrics`（TTFT、吞吐、KV 占用、排队），网关暴露业务指标 |

> ⚠️ 仓库自带的 `requirements.txt` 写的是 `vllm==0.6.4`——那是给 Omni（transformers 路线）演示用的，
> **0.6.4 不支持 Qwen2.5-VL 架构**，VL 服务化必须换 vLLM ≥ 0.7.3（建议 0.8.5 以上）。

## 1. 快速开始（单机 24G 显卡，30 分钟）

### 1.1 环境要求

| 项 | 要求 |
|---|---|
| 操作系统 | Linux（Ubuntu 22.04 推荐）/ Windows 仅用于开发调试 |
| GPU | RTX 4090 24G 可跑（单并发）；A100 40G / L20 48G 舒适；H20 96G 可跑 32B |
| 驱动 | NVIDIA ≥ 550，CUDA 12.4 运行时（vLLM 自带 CUDA 12.x wheel） |
| Python | 3.10 – 3.12 |
| 磁盘 | ≥ 60GB（权重 16.6GB + venv + 缓存） |
| 内存 | ≥ 32GB |

### 1.2 四步跑通（以下命令在仓库根目录执行；`deploy/` 即本目录）

```bash
# 1) 建虚拟环境并装 vLLM
python3 -m venv /opt/shizhengpt/venv
source /opt/shizhengpt/venv/bin/activate
pip install -U pip
pip install "vllm>=0.8.5"          # 自动带 torch/cuda 依赖，约 3-5GB

# 2) 下载权重（国内走镜像，约 16.6GB）
export HF_ENDPOINT=https://hf-mirror.com
pip install -U "huggingface_hub[cli]"
hf download FreedomIntelligence/ShizhenGPT-7B-VL --local-dir /opt/models/ShizhenGPT-7B-VL

# 3) 启动推理引擎（前台跑通再转 systemd）
bash deploy/start_vllm.sh /opt/models/ShizhenGPT-7B-VL

# 4) 另开终端启动网关
cd deploy/gateway && pip install -r requirements.txt
export VLLM_BASE=http://127.0.0.1:8000/v1
export SHIZHENGPT_API_KEYS=sk-demo-123
uvicorn app:app --host 127.0.0.1 --port 8080
```

### 1.3 验证

```bash
# 引擎直连
curl -s http://127.0.0.1:8000/v1/models | head -c 400

# 网关自检（含一次真实推理）
python deploy/client/smoke_test.py --base http://127.0.0.1:8080 --key sk-demo-123 \
       --image deploy/samples/test_image.jpg
```

> 服务器安装建议一次性铺平：`sudo cp -r deploy/* /opt/shizhengpt/`，之后所有路径按 `/opt/shizhengpt/gateway`、
> `/opt/shizhengpt/client` 引用，与《ShizhenGPT-7B-VL API 化部署方案》第 3 章命令完全一致。

## 2. 目录说明

```
shizhengpt-deploy/
├─ README.md                     本文件
├─ .env.example                  环境变量模板
├─ deploy/
│  ├─ start_vllm.sh              Linux 启动 vLLM（含显存/图片 token 保护参数）
│  ├─ start_vllm.ps1             Windows 开发机启动脚本
│  └─ download_weights.sh        下载权重（HF 镜像 / ModelScope 双通道）
├─ gateway/
│  ├─ app.py                     网关主程序（OpenAI 兼容 + 中医任务接口）
│  ├─ prompts.py                 提示词模板（舌象/面象/体质/报告解读 + JSON schema）
│  ├─ requirements.txt
│  └─ Dockerfile
├─ client/
│  ├─ smoke_test.py              全链路自检（无第三方依赖）
│  ├─ example_vision.py          openai SDK 图片调用示例
│  ├─ example_text.py            纯文本调用示例
│  └─ benchmark.py               压测/TTFT/吞吐采集
├─ ops/
│  ├─ systemd/shizhengpt-vllm.service
│  ├─ systemd/shizhengpt-gateway.service
│  ├─ nginx.conf                 反代 + TLS + 限流 + 体积上限
│  └─ prometheus.yml             采集配置
└─ docker-compose.yml            一键起 gateway（vLLM 建议裸机起）
```

## 3. 关键参数（为什么这么设）

| 参数 | 值 | 说明 |
|---|---|---|
| `--max-model-len` | 8192 | VL 场景单轮足够；开太大 KV 吃显存 |
| `--limit-mm-per-prompt` | `{"image": 2, "video": 0}` | 一次最多 2 张图（舌象+面象），禁视频 |
| `--mm-processor-kwargs` | `{"max_pixels": 151200}` | **必须限制**：即 360×420，与官方 demo 一致；不限制时单图可膨胀到数千 token |
| `--gpu-memory-utilization` | 0.90 | 24G 卡留 2.4GB 给驱动/其他进程 |
| `--served-model-name` | shizhengpt-vl | 客户端统一用这个模型名，与权重路径解耦 |
| `--enable-prefix-caching` | 开 | 系统提示词固定，命中率高，TTFT 明显下降 |
| 网关 `UPSTREAM_TIMEOUT` | 90s | 单图长回答可能 60s+，别用 30s |

**显存估算（bf16 权重 16.6GB）**

| 卡 | 权重 | KV+激活（8K 上下文，2 图） | 并发建议 |
|---|---|---|---|
| 4090 24G | 16.6 | ~4.5 | 1–2 |
| L20/A10 24G | 16.6 | ~4.5 | 1–2（A10 算力弱，延迟高） |
| A100 40G | 16.6 | ~6 | 4–8 |
| L40S 48G | 16.6 | ~6 | 6–10 |

## 4. 接口

### 4.1 任务接口（推荐业务方用这个）

`POST /v1/shizheng/vision`（multipart）

| 字段 | 说明 |
|---|---|
| `image` | 图片文件（jpg/png/webp，≤8MB） |
| `question` | 用户问题，如"我舌苔厚吗？" |
| `task` | `tongue` 舌象 / `face` 面象 / `constitution` 体质辨识 / `report` 报告解读 |
| `json_mode` | `true` 时要求模型输出 JSON（schema 在 `prompts.py`） |

返回：`{"request_id","task","answer","structured","usage","latency_ms","disclaimer"}`

### 4.2 OpenAI 兼容接口（已有系统直接换 base_url）

`POST /v1/chat/completions`，请求体与 OpenAI 一致，支持 `image_url` 的 `data:` base64。
网关会自动：校验 API Key → 限制图片大小/张数 → 修正 EXIF 方向并缩放到 360×420 上限 → 注入中医系统提示词与免责声明 → 记录审计日志。

## 5. 运维要点

- **只在 127.0.0.1 监听 vLLM**，公网只开 Nginx 443；
- `systemd` 两个 unit 分别管引擎与网关，`Restart=always`；
- 日志：引擎 `journalctl -u shizhengpt-vllm`，网关 JSONL 审计 `AUDIT_LOG`；
- 监控：`/metrics` 采集 `vllm:num_requests_waiting`、`vllm:time_to_first_token_seconds`、`vllm:gpu_cache_usage_perc`；
- 告警阈值建议：TTFT P99 > 3s、等待队列 > 5、5xx 比例 > 1%、显存 > 92%；
- 成本：按量 GPU（AutoDL 4090 约 2 元/小时），低峰关机；日均 200 次以内按量比包月划算。

### 5.1 API Key 是自己造的，不是申请来的

网关的鉴权是一次"名单比对"：读环境变量 `SHIZHENGPT_API_KEYS`（英文逗号分隔，可放 N 个），
请求头带 `X-API-Key` 或 `Authorization: Bearer`，命中集合即放行，否则 401。没有签发环节。

```bash
openssl rand -hex 32                      # 64 字符随机串
echo "sk-shz-prod-wenxin-$(openssl rand -hex 16)"   # 建议加可读前缀，便于审计区分租户
# 写进 /etc/shizhengpt/gateway.env（chmod 600）
SHIZHENGPT_API_KEYS=sk-shz-prod-a-1f3c...,sk-shz-prod-b-77ae...
sudo systemctl restart shizhengpt-gateway
```

- **一个调用方一把 key**：限流（`RATE_LIMIT_RPS`）与日配额（`RATE_LIMIT_DAILY`）按 key 指纹分别计数；
- **未设置 `SHIZHENGPT_API_KEYS` 时网关拒绝启动**（避免静默用演示 key `sk-demo-123`）；本机调试要放行须显式
  `SHIZHENGPT_ALLOW_INSECURE_DEFAULT=true`；
- **轮换四步**：新 key 追加 → 重启 → 通知切换并看审计日志归零 → 删旧 key 再重启（无热加载，改 key 必须重启）；
- 审计日志里 key 字段是 **sha256 前 16 位指纹**，不落明文。

### 5.2 云 GPU / 公网接入

原则：引擎 8000 与网关 8080 永远只绑 `127.0.0.1`，云主机上只有 Nginx 监听 `0.0.0.0:443`。

| 方式 | 适用 | 客户端 base_url |
|---|---|---|
| 弹性公网 IP + 域名 + HTTPS | 生产（唯一推荐） | `https://api.你的域名/v1` |
| SSH 隧道 `ssh -N -L 8080:127.0.0.1:8080 user@host` | 平台不给入站权限 / AutoDL 类按小时实例 | `http://127.0.0.1:8080/v1` |
| `cloudflared tunnel --url http://127.0.0.1:8080` | 无公网 IP、临时演示 | 隧道分配的域名 |

安全组只放 22/443；`8000`、`8080` 绝不做端口映射；证书用 `certbot --nginx` 并启用自动续期。
AutoDL/恒源云类平台的映射地址通常没有 443/证书，适合 POC 不适合生产。详见方案文档 3.11 节。

## 6. 与 DeepSeek 的关系（重要）

- **不能把底座换成 DeepSeek**：权重是在 Qwen2.5-VL-7B 上继续预训练的，换底座=重新训练；
- **不需要"买 Qwen"**：Qwen2.5-VL 是 Apache-2.0 开源权重，自托管不产生授权费，只为 GPU 付费；
- **DeepSeek API 现已支持视觉**（`deepseek-flash`，`deepseek-v4-pro` 不支持），所以"纯 API 路线"可行且极便宜；
  但它对中医舌象/面象的细粒度语义远不如中医专用模型，建议做**兜底/对照**而非主力。
- 官方结论：主力自建 7B-VL（图像），文本推理可混用 DeepSeek（成本最优），详见文档《ShizhenGPT-7B-VL API 化部署方案》第 8 章。
