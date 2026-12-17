# `192.168.1.20` 部署 `llama.cpp` (`llama-server` Router Mode) 接入指南

> **目标**：在 `192.168.1.20`（NVIDIA RTX 5880 Ada 48GB / Ubuntu 24）上从源码编译支持 CUDA 的 `llama.cpp`，部署原生支持多模型按需加载/卸载（Router Mode）的 `llama-server`，与现有 Ollama (`:11434`) 安全并存，并通过标准 OpenAI 协议接入 Lexis Wiki（`gemma4-31b` 主生成 + `qwen3.8-27b` 独立裁判，均采用 `UD-Q8_K_XL` 高精度量化）。

---

## 1. 在 `192.168.1.20` 上编译 `llama.cpp`（CUDA 版）

登录 `192.168.1.20`，安装 `git`、`cmake`、`build-essential` 与 NVIDIA CUDA Toolkit（`nvcc --version`），并针对 RTX 5880 Ada 架构（算力 `89`）编译：

```bash
# 安装编译依赖与 CUDA Toolkit
sudo apt update && sudo apt install -y nvidia-cuda-toolkit cmake build-essential git libcurl4-openssl-dev

# 确认 nvcc 正常
nvcc --version

mkdir -p ~/opt && cd ~/opt
git clone --depth=1 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# 开启 GGML_CUDA=ON，显式指定 Ada 架构算力 89（编译速度更快）
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --config Release -j "$(nproc)" --target llama-server llama-cli
```

验证编译产物与显卡识别：

```bash
~/opt/llama.cpp/build/bin/llama-server --version
~/opt/llama.cpp/build/bin/llama-cli --list-devices
```

---

## 2. 下载 `UD-Q8_K_XL` 模型与配置 Router Mode (`models.ini`)

将所有 `.gguf` 文件统一平铺存放在 `/mnt/nvme/cpp_models/`：

```bash
sudo mkdir -p /mnt/nvme/cpp_models ~/opt/llama-config
sudo chown -R "$USER:$USER" /mnt/nvme/cpp_models

# 使用 ModelScope 下载两个模型的 UD-Q8_K_XL 版本
python3 -m venv ~/opt/ms-venv
~/opt/ms-venv/bin/pip install -U modelscope


~/opt/ms-venv/bin/modelscope download --model unsloth/Qwen3.8-27B-GGUF \
  --include "*UD-Q8_K_XL*.gguf" \
  --local_dir /mnt/nvme/cpp_models

~/opt/ms-venv/bin/modelscope download --model unsloth/gemma-4-31B-it-GGUF \
  --include "*UD-Q8_K_XL*.gguf" \
  --local_dir /mnt/nvme/cpp_models

~/opt/ms-venv/bin/modelscope download --model unsloth/gemma-4-12b-it-GGUF \
  --include "*UD-Q8_K_XL*.gguf" \
  --local_dir /mnt/nvme/cpp_models  

```

自动匹配实际文件名并生成 `~/opt/llama-config/models.ini`：

```bash
GEMMA_FILE=$(ls /mnt/nvme/cpp_models/*gemma-4-31B*UD-Q8_K_XL*.gguf | head -n 1)
QWEN_FILE=$(ls /mnt/nvme/cpp_models/*Qwen3.8-27B*UD-Q8_K_XL*.gguf | head -n 1)

cat <<EOF > ~/opt/llama-config/models.ini
[*]
; 单卡只允许同时驻留 1 个大模型，切换模型时自动 LRU 卸载旧模型
models-max = 1
models-autoload = 1

; OpenAI 协议不传 num_ctx，必须在服务端统一设好（与 wiki_config.json 对齐）
ctx-size = 16384
flash-attn = on
cache-type-k = q8_0
cache-type-v = q8_0
n-gpu-layers = 999
jinja = on

[gemma4-31b]
model = ${GEMMA_FILE}

[qwen3.8-27b]
model = ${QWEN_FILE}
EOF

# 检查生成的路径是否准确
cat ~/opt/llama-config/models.ini
```

> [!IMPORTANT]
> `[gemma4-31b]` 和 `[qwen3.8-27b]` 的方括号名字就是 `/v1/models` 暴露出来的模型名，需与 `wiki_config.json` 里的 `model` / `judge_model` 保持一致。

---

## 3. 启动 `llama-server`（支持手工测试 & `systemd` 常驻）

### 3.1 前台试跑

```bash
~/opt/llama.cpp/build/bin/llama-server \
  --models-preset ~/opt/llama-config/models.ini \
  --models-max 1 \
  --host 0.0.0.0 \
  --port 8080
```

### 3.2 注册 `systemd` 服务（推荐）

创建并启用 `/etc/systemd/system/llama-server.service`：

```bash
sudo tee /etc/systemd/system/llama-server.service > /dev/null <<EOF
[Unit]
Description=llama.cpp Router Mode Server
After=network.target
RequiresMountsFor=/mnt/nvme

[Service]
Type=simple
User=huanan
ExecStart=/home/huanan/opt/llama.cpp/build/bin/llama-server --models-preset /home/huanan/opt/llama-config/models.ini --models-max 1 --host 0.0.0.0 --port 8080
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now llama-server
sudo systemctl status llama-server
```

> [!WARNING]
> **与 Ollama 共存注意事项**：Ollama 占用 `:11434`，`llama-server` 占用 `:8080`，端口不冲突；但**切勿同时让两个引擎都在显存里驻留大模型**。切到 `llama-server` 前，先运行 `ollama ps` 确认 Ollama 已释放显存（如有驻留可用 `ollama stop <model>` 释放）。

---

## 4. 验证 Router Mode 接口

在开发机或 `192.168.1.20` 上测试：

```bash
# 1. 列出已注册模型及加载状态
curl -s http://192.168.1.20:8080/v1/models | python3 -m json.tool

# 2. 发送一条对话请求（首次会自动加载 gemma4-31b）
curl -s http://192.168.1.20:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma4-31b",
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 16
  }'

# 3. 测试主动卸载显存（Lexis Wiki 在切换 judge_model 时会自动调用此接口）
curl -s -X POST http://192.168.1.20:8080/models/unload \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma4-31b"}'
```

---

## 5. 接入 Lexis Wiki

Lexis Wiki 的 OpenAI 后端已原生适配 `llama-server` Router Mode：
- `list_models()`：自动兼容 `http://192.168.1.20:8080` 与 `http://192.168.1.20:8080/v1`；
- `unload_model()`：在切换 `model` 与 `judge_model` 时自动调用 `POST /models/unload` 释放显存；
- `_chat_openai()`：自动剔除 Ollama 专属参数（`keep_alive`、`num_ctx`、`num_predict`、`think`）。

### 方式 A：直接修改 `wiki_config.json`

```json
{
    "api_type": "openai",
    "api_url": "http://192.168.1.20:8080",
    "api_key": "ollama",
    "model": "gemma4-31b",
    "judge_model": "qwen3.8-27b"
}
```

### 方式 B：通过 CLI / Dashboard 切换

- **Dashboard**：在右上角设置面板将 `API Engine` 改为 `openai`，`API URL` 填入 `http://192.168.1.20:8080`，下拉选择 `gemma4-31b` 和 `qwen3.8-27b` 后保存。
- **切回 Ollama**：只需把 `api_type` 改回 `"ollama"`、`api_url` 改回 `"http://192.168.1.20:11434"` 并恢复对应模型名即可，零代码改动。
