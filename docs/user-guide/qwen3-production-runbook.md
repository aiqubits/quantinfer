# QuantInfer Qwen3-0.6B CPU 单机试运行 Runbook

本文档适用于 Qwen3-0.6B Dense、Linux x86_64 CPU、单序列 Prefill/Decode 和 Q8_0
线性层量化。默认构建保留 CPU Scalar；可选 SIMD 构建见下文。当前仓库提供 CLI
推理入口和可选 HTTP 服务；本文只覆盖 CLI 单机流程，新增原生 QIF 路径并保留 GGUF
兼容命令。实际支持矩阵与性能延期决策见[当前交付入口](../architecture/qwen3-software-mvp-closeout.md)。

运行代码应固定为经过 CI 验证的 commit。发布时将本文示例中的提交替换为实际批准的 commit。

下列命令保留 CPU Scalar/Q8_0 的兼容流程。原生 QIF、K-quant、显式 F16 KV、
多请求和 HTTP 等能力已有实现，其已验收组合、源码及状态分别见
[验收范围](../architecture/qwen3-acceptance-scope.md)与
[交付核验](../architecture/qwen3-x86-delivery-audit.md)。本文的支持表只描述本流程。
此前源码 `77c4197` 的原始必需验收已通过，已合入相同整树的 main `299284e`；
实际 main 的本轮 Qwen 模型门禁与 CI 也已核验，既有其它 checkpoint 失败单独保留。
交付文档的实际发布状态由 [PR #57](https://github.com/aiqubits/quantinfer/pull/57)记录；
后续 Q8 已随 #58 合入 main `ff0ea010`，其原始源码与实际 main 校准/模型 smoke
已分别核验；最新工具和文档提交按对应 PR 的实际检查确认。
`<APPROVED_COMMIT>` 应填写实际批准用于部署的提交，不能以历史报告中的 source77
代称新的程序。新部署保留程序/模型摘要与构建 features；版本 `0.1.0` 不代表已正式发布。

## 1. 支持范围

| 项目 | 支持范围 |
| --- | --- |
| 模型 | Qwen3-0.6B Dense |
| 设备 | CPU Scalar |
| 输入权重 | 单个或索引描述的 SafeTensors 分片 |
| GGUF 浮点类型 | F32、F16、BF16，加载时转为 F32 |
| 默认发布容器 | 原生 QIF SINGLE；PACKAGE/codec 的组合验收见交付入口 |
| 量化 | Q8_0，量化线性投影层 |
| 生成 | 单序列 Prefill、Decode、KV Cache、EOS、temperature、seed |
| tokenizer | tokenizer.json 的 BPE vocab 和 merges |
| 服务 | CLI 单次生成 |

本流程为单序列 CPU 入口。Qwen3 MoE、sliding-window 和 custom RoPE scaling 保持未支持；已有调度/HTTP 路径使用各自的执行入口与限定验收。

## 2. 主机准备

以下命令适用于 Debian/Ubuntu。模型、GGUF 和日志目录由 `quantinfer` 用户管理。

```bash
sudo apt-get update
sudo apt-get install -y build-essential git ca-certificates coreutils python3-full python3-venv curl time
sudo useradd --system --home /opt/quantinfer --shell /usr/sbin/nologin quantinfer || true
sudo install -d -o quantinfer -g quantinfer -m 0750 \
  /opt/quantinfer/releases \
  /opt/quantinfer/models \
  /opt/quantinfer/jobs \
  /opt/quantinfer/.venv \
  /opt/quantinfer/.cache \
  /var/lib/quantinfer/logs
sudo install -d -o quantinfer -g quantinfer -m 0750 \
  /opt/quantinfer/models/qwen3 \
  /opt/quantinfer/models/source \
  /opt/quantinfer/.cache/pip
if ! command -v rustup >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
if [ -f "$HOME/.cargo/env" ]; then
  . "$HOME/.cargo/env"
fi
export PATH="$HOME/.cargo/bin:$PATH"
rustup toolchain install 1.99.1
rustup component add --toolchain 1.99.1 rustfmt clippy
```

## 3. 获取并固定代码

```bash
sudo git clone https://github.com/aiqubits/quantinfer.git /opt/quantinfer/src
cd /opt/quantinfer/src
git checkout <APPROVED_COMMIT>
git rev-parse HEAD
```

构建前执行与 CI 相同的检查。

```bash
cargo fmt --all -- --check
cargo check --workspace --locked
cargo test --workspace --locked
cargo run --locked -p quantinfer-xtask -- bench
cargo clippy --workspace --all-targets --locked -- -D warnings
```

构建并安装到版本目录。`RELEASE_ID` 使用代码 commit 的短 SHA 或内部发布编号。

```bash
RELEASE_ID=<APPROVED_COMMIT>
cargo build --release --locked -p quantinfer-convert -p quantinfer-cli
sudo install -d -o quantinfer -g quantinfer -m 0755 "/opt/quantinfer/releases/$RELEASE_ID"
sudo install -m 0755 target/release/quantinfer-convert "/opt/quantinfer/releases/$RELEASE_ID/quantinfer-convert"
sudo install -m 0755 target/release/quantinfer-cli "/opt/quantinfer/releases/$RELEASE_ID/quantinfer-cli"
sudo ln -sfn "/opt/quantinfer/releases/$RELEASE_ID" /opt/quantinfer/current
test -x "/opt/quantinfer/current/quantinfer-convert"
test -x "/opt/quantinfer/current/quantinfer-cli"
readlink -f /opt/quantinfer/current/quantinfer-cli
```

若部署选择已有 CPU SIMD 路径，应在安装前使用以下构建，并记录与默认构建的区别：

```bash
cargo build --release --locked -p quantinfer-cli --features cpu-simd
cargo build --release --locked -p quantinfer-convert --features quantinfer/cpu-simd
```

按上文相同安装命令将选定二进制放入版本目录；不同 feature 构建不要复用同一发布编号。
`--threads` 与实际 ISA/dispatch 以 profile 报告为准，不能仅凭 CPU 型号或构建开关推断
执行了某个 ISA。此处不启用尚未合入的 PR #60 attention 优化。

## 4. 下载 Qwen3 0.6B 模型

`Qwen/Qwen3-0.6B` 提供单个 `model.safetensors`，适合作为当前流程的示例。更大的模型可以使用 `model.safetensors.index.json`，转换器会按索引读取分片。

创建项目专用虚拟环境并安装 Hugging Face Hub CLI。

```bash
sudo install -d -o quantinfer -g quantinfer -m 0750 /opt/quantinfer/.venv
sudo install -d -o quantinfer -g quantinfer -m 0750 /opt/quantinfer/models /opt/quantinfer/models/source
sudo -H -u quantinfer python3 -m venv /opt/quantinfer/.venv
sudo -H -u quantinfer /opt/quantinfer/.venv/bin/python -m pip install --upgrade pip huggingface_hub
```

公共模型无需登录。私有模型先执行以下命令。

```bash
sudo -H -u quantinfer /opt/quantinfer/.venv/bin/hf auth login
```

本示例固定 Hugging Face revision `c1899de289a04d12100db370d81485cdf75e47ca`，发布记录必须保留该值。

```bash
MODEL_REVISION=c1899de289a04d12100db370d81485cdf75e47ca
sudo install -d -o quantinfer -g quantinfer -m 0750 /opt/quantinfer/models/source/qwen3-0.6b
sudo -H -u quantinfer /opt/quantinfer/.venv/bin/hf download Qwen/Qwen3-0.6B \
  config.json \
  tokenizer.json \
  tokenizer_config.json \
  merges.txt \
  vocab.json \
  model.safetensors \
  --revision "$MODEL_REVISION" \
  --local-dir /opt/quantinfer/models/source/qwen3-0.6b
```

记录模型文件校验和。

```bash
cd /opt/quantinfer/models/source/qwen3-0.6b
sudo -H -u quantinfer sha256sum config.json tokenizer.json tokenizer_config.json merges.txt vocab.json model.safetensors \
  | sudo -H -u quantinfer tee input.sha256 >/dev/null
```

记录新下载文件的摘要不等于验证来源。转换前，使用已批准源码中的固定 manifest
校验实际需要的 config、tokenizer、template 与权重；权重还检查固定长度：

```bash
SOURCE=/opt/quantinfer/models/source/qwen3-0.6b
sudo -H -u quantinfer python3 - \
  /opt/quantinfer/src/model-zoo/manifests/qwen3-0.6b.json "$SOURCE" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

manifest = json.loads(Path(sys.argv[1]).read_text())
source = Path(sys.argv[2])
for item in [*manifest["artifacts"], manifest["weights"]]:
    path = source / item["path"]
    if "size_bytes" in item and path.stat().st_size != item["size_bytes"]:
        raise SystemExit(f"size mismatch: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != item["sha256"]:
        raise SystemExit(f"SHA-256 mismatch: {path.name}")
    print(f"verified {path.name}: {item['sha256']}")
PY
```

缺失或不一致时停止，不重新生成预期摘要来接受当前下载。额外的 merges/vocab 文件
可留作下载记录；实际转换所需的四个已固定输入以上述 manifest 为准。

转换器支持 `model.safetensors.index.json`，并按索引校验、定位和读取分片。
这项格式能力有独立软件回归；当前真实 checkpoint 验收仍仅为本节固定的 Qwen3-0.6B。
其它 checkpoint 的模板、数值、内存和性能需要各自的原始验收，当前不预设其结果。

## 5. 发布 Q8_0 模型

### 5.1 原生 QIF

默认软件交付使用原生 QIF。以下示例显式选择 SINGLE/none，并绑定官方模板：

```bash
set -euo pipefail
SOURCE=/opt/quantinfer/models/source/qwen3-0.6b
MODEL_DIR=/opt/quantinfer/models/qwen3/<APPROVED_COMMIT>
sudo install -d -o quantinfer -g quantinfer -m 0750 "$MODEL_DIR"
sudo -H -u quantinfer /opt/quantinfer/current/quantinfer-convert \
  --config "$SOURCE/config.json" \
  --weights "$SOURCE/model.safetensors" \
  --tokenizer "$SOURCE/tokenizer.json" \
  --tokenizer-config "$SOURCE/tokenizer_config.json" \
  --output-format qif --qif-profile single --qif-codec none \
  --output "$MODEL_DIR/qwen3-q8_0.qif" --quantize q8_0
sudo -H -u quantinfer sha256sum "$MODEL_DIR/qwen3-q8_0.qif" \
  | sudo -H -u quantinfer tee "$MODEL_DIR/qwen3-q8_0.qif.sha256" >/dev/null
sudo -H -u quantinfer ln -sfn "$MODEL_DIR" /opt/quantinfer/models/qwen3/current
```

转换输出的 artifact hash 与源码、features、原始模型 hash 一同保存。更换 codec、
profile、量化或 KV 设置需要记录新的组合，不能自动沿用另一份产物的验收结论。

### 5.2 兼容 GGUF

以下保留原有 Q8_0 GGUF 转换命令，使用与 QIF 不同的文件名：

```bash
set -euo pipefail
SOURCE=/opt/quantinfer/models/source/qwen3-0.6b
MODEL_DIR=/opt/quantinfer/models/qwen3/<APPROVED_COMMIT>
sudo install -d -o quantinfer -g quantinfer -m 0750 "$MODEL_DIR"
sudo -H -u quantinfer /opt/quantinfer/current/quantinfer-convert \
  --config "$SOURCE/config.json" \
  --weights "$SOURCE/model.safetensors" \
  --tokenizer "$SOURCE/tokenizer.json" \
  --output-format gguf \
  --output "$MODEL_DIR/qwen3-q8_0.gguf" \
  --quantize q8_0
sudo -H -u quantinfer sha256sum "$MODEL_DIR/qwen3-q8_0.gguf" \
  | sudo -H -u quantinfer tee "$MODEL_DIR/qwen3-q8_0.gguf.sha256" >/dev/null
sudo -H -u quantinfer ln -sfn "$MODEL_DIR" /opt/quantinfer/models/qwen3/current
```

转换器会校验 SafeTensors 文件结构、Tensor 数据长度、Qwen3 配置约束、required Tensor 名称和 canonical 名称重复。完整 Tensor shape 语义会在 GGUF 模型加载时继续校验。

## 6. 检查产物

### 6.1 QIF

```bash
set -euo pipefail
sudo -H -u quantinfer /opt/quantinfer/current/quantinfer-cli \
  inspect --input /opt/quantinfer/models/qwen3/current/qwen3-q8_0.qif --json \
  | sudo -H -u quantinfer tee /var/lib/quantinfer/logs/inspect-qif.json
sudo -H -u quantinfer /opt/quantinfer/current/quantinfer-cli \
  verify --input /opt/quantinfer/models/qwen3/current/qwen3-q8_0.qif --json \
  | sudo -H -u quantinfer tee /var/lib/quantinfer/logs/verify-qif.json
```

`inspect` 查看控制区与 tensor 清单；`verify` 验证实际 payload。两者不替代模型数值
对照，也不承诺任意输入的完整安全证明。

### 6.2 GGUF

```bash
set -o pipefail
sudo -H -u quantinfer /opt/quantinfer/current/quantinfer-cli \
  inspect-gguf \
  --input /opt/quantinfer/models/qwen3/current/qwen3-q8_0.gguf \
  | sudo -H -u quantinfer tee /var/lib/quantinfer/logs/inspect-qwen3.log
```

查看 Tensor inventory 中的关键 Tensor。

```bash
grep -E 'token_embd\.weight|output_norm\.weight|blk\.0\.attn_q\.weight|blk\.0\.ffn_down\.weight' \
  /var/lib/quantinfer/logs/inspect-qwen3.log
```

查看关键 metadata key。

```bash
grep -E 'metadata_key=(general\.architecture|qwen3\.context_length|qwen3\.embedding_length|qwen3\.vocab_size|qwen3\.feed_forward_length|qwen3\.block_count|qwen3\.attention\.head_count|qwen3\.attention\.head_count_kv|qwen3\.attention\.head_dim|qwen3\.rope\.freq_base|qwen3\.attention\.layer_norm_rms_epsilon|tokenizer\.ggml\.tokens|tokenizer\.ggml\.merges|tokenizer\.ggml\.eos_token_id)' \
  /var/lib/quantinfer/logs/inspect-qwen3.log
```

`inspect-gguf` 输出 metadata 数量、metadata key 和 Tensor inventory。模型加载阶段会读取必要 metadata 并校验其类型、必要字段和 Tensor shape，`inspect-gguf` 本身不校验 metadata 值。

## 7. 推理 smoke test

### 7.0 原生 QIF

对原生 QIF 使用以下独立操作示例；它不是原固定验收采样器，不用于重采样替换失败。
不传 `--think` 时使用非思考模式；生成结果只用于操作检查，不等同于任务质量证明。

```bash
set -euo pipefail
QWEN_QIF_REPORT="/var/lib/quantinfer/logs/qif-smoke-$(date -u +%Y%m%dT%H%M%SZ).json"
test ! -e "$QWEN_QIF_REPORT"
sudo -H -u quantinfer /opt/quantinfer/current/quantinfer-cli \
  generate --backend cpu \
  --input /opt/quantinfer/models/qwen3/current/qwen3-q8_0.qif \
  --prompt "请用一句话说明 QuantInfer 的用途。" --chat \
  --max-new-tokens 64 --max-sequence-length 2048 \
  --prefill-chunk-size 128 --threads 1 --temperature 0 \
  --profile --profile-report "$QWEN_QIF_REPORT" \
  | sudo -H -u quantinfer tee "$QWEN_QIF_REPORT.log"
```

检查 `prompt_tokens`、`generated_tokens`、`generated_text`、退出状态及 JSON 中实际
CPU dispatch。profile 路径须为新文件；时间/RSS 是该次运行的观测，当前仅记录性能
波动，不据此实施优化或宣称通过原始性能矩阵。

以下 7.1/7.2 保留原 GGUF 兼容 smoke 参数，未修改其历史协议。

### 7.1 Token ID 测试

显式 token ID 测试模型加载、Prefill、Decode、KV Cache 和 EOS 参数处理。

```bash
set -o pipefail
sudo -H -u quantinfer /opt/quantinfer/current/quantinfer-cli \
  generate \
  --input /opt/quantinfer/models/qwen3/current/qwen3-q8_0.gguf \
  --tokens 1,2,3 \
  --max-new-tokens 16 \
  --max-sequence-length 4096 \
  --temperature 0 \
  --eos-token-id 151645 \
  | sudo -H -u quantinfer tee /var/lib/quantinfer/logs/smoke-token-ids.log
```

### 7.2 自然语言对话测试

`generate` 当前是非流式 CLI。CLI 的 `generate` 路径会完成模型加载、tokenizer 编码、Prefill 和 Decode，最后一次性打印 token、阶段耗时和 `generated_text`。`--chat` 生成 Qwen3-0.6B 单轮 prompt，不会启用流式输出。stdout 重定向到文件时，终端不会显示结果，`cmp` 在两个文件相同时也不会输出任何文本。该测试验证生成字段存在、`generated_text` 非空白且两次生成 token 一致，不验证回答事实正确性。

使用 `tee` 同时保留日志和终端输出，并让 pipeline 传播 CLI 失败状态。

```bash
set -euo pipefail
for run in 1 2; do
  if ! sudo -H -u quantinfer /opt/quantinfer/current/quantinfer-cli \
    generate \
    --input /opt/quantinfer/models/qwen3/current/qwen3-q8_0.gguf \
    --prompt "请用一句话说明 QuantInfer 的用途。" \
    --chat \
    --max-new-tokens 16 \
    --max-sequence-length 4096 \
    --temperature 0 \
    2>&1 | sudo -H -u quantinfer tee "/var/lib/quantinfer/logs/smoke-prompt-${run}.log"; then
    exit 1
  fi
done
grep -E '^(prompt_tokens|generated_tokens|generated_text)=' \
  /var/lib/quantinfer/logs/smoke-prompt-1.log
python3 - <<'PY'
from pathlib import Path

for run in (1, 2):
    log = Path(f"/var/lib/quantinfer/logs/smoke-prompt-{run}.log").read_text()
    for marker in ("prompt_tokens=", "generated_tokens=", "generated_text="):
        if marker not in log:
            raise SystemExit(f"missing {marker} in smoke-prompt-{run}.log")
    generated_text = log.split("generated_text=", 1)[1]
    if not generated_text.strip():
        raise SystemExit(f"generated_text is empty or whitespace in smoke-prompt-{run}.log")
PY
cmp \
  <(grep '^generated_tokens=' /var/lib/quantinfer/logs/smoke-prompt-1.log) \
  <(grep '^generated_tokens=' /var/lib/quantinfer/logs/smoke-prompt-2.log) \
  && printf '%s\n' 'deterministic generated_tokens: PASS'
```

按以下顺序判断结果。

- 没有 `prompt_tokens=`，表示 tokenizer、Chat Template 或 GGUF tokenizer metadata 在 Prefill 前失败。查看日志中的 `quantinfer:` 错误。
- 有 `prompt_tokens=` 但没有 `generated_tokens=`，表示模型加载、Prefill 或 Decode 失败。检查 `quantinfer:` 错误和进程退出码。
- 有 `generated_tokens=` 但 `generated_text=` 为空或只含空白，表示生成结果可能只包含 special token、换行或其它空白字符。先检查 `generated_tokens`，再检查 tokenizer metadata、Chat Template 和 EOS 配置。
- 进程仍在运行且日志为空时，先检查原 PID、CPU/内存与退出状态；非流式 CLI 在完成后才输出。验收继续使用原句柄和固定参数。独立 smoke 若需要其它生成长度，应在原任务实际结束后以新日志记录，不覆盖或替代原验收。

真实 tokenizer vectors、独立 checkpoint logits 与完整 KV 的实现、执行集合和报告身份见专门的 [conformance 范围](../architecture/qwen3-acceptance-scope.md)；本文字段检查不替代这些结果。

## 8. 资源基线

```bash
set -o pipefail
sudo -H -u quantinfer /usr/bin/time -v \
  /opt/quantinfer/current/quantinfer-cli \
  generate \
  --input /opt/quantinfer/models/qwen3/current/qwen3-q8_0.gguf \
  --prompt "health check" \
  --max-new-tokens 16 \
  --max-sequence-length 4096 \
  --temperature 0 \
  2>&1 | sudo -H -u quantinfer tee /var/lib/quantinfer/logs/resource-baseline.log >/dev/null
```

记录 CPU 型号、核心数、GGUF 大小、峰值 RSS、`prefill_ms`、`decode_ms`、`decode_tokens` 和 `decode_tokens_per_sec`。
`quantinfer-xtask bench` 使用合成矩阵检查多种量化 CPU 算子，不代表真实模型吞吐；
`conformance-synthetic` 也不运行真实模型。性能优化及同机外部性能分母待实际环境。

`--max-sequence-length` 限制 KV Cache 的最大序列长度。Qwen3-0.6B 的模型配置是 40960，keys 和 values 使用 F32 时理论容量约为 8.75 GiB。目标主机应先使用 4096 或更小值完成内存基线，再按业务上下文需求逐步增加。

### 可选的阶段资源诊断

使用具有 `--trace-phase-resources` 的已批准程序，并为每次诊断选择新的报告路径。
以下命令单独观测 CPU 阶段资源，继续使用上文模型入口：

```bash
set -o pipefail
QWEN_PHASE_REPORT="/var/lib/quantinfer/logs/phase-$(date -u +%Y%m%dT%H%M%SZ).json"
sudo -H -u quantinfer /opt/quantinfer/current/quantinfer-cli \
  generate --backend cpu \
  --input /opt/quantinfer/models/qwen3/current/qwen3-q8_0.gguf \
  --prompt "health check" --max-new-tokens 16 \
  --max-sequence-length 4096 --temperature 0 \
  --profile --profile-report "$QWEN_PHASE_REPORT" --trace-phase-resources
```

该选项要求 CPU 与 `--profile-report`，默认不启用。报告增加
`diagnostics.phase_resources`，记录 `model_read`、`model_setup`、`prefill` 和
`decode_loop` 的进程全部线程 CPU ticks、page faults 与观察窗口；Linux procfs/
clock 读取失败会明确标为 unavailable。它不是逐 kernel 的 cycles/instructions 或能耗。
`decode_loop` 包括 token 选择和最后一次 forward，与 `profile_decode_ms` 的计时范围不同。

固定原始性能门禁使用其原命令和样本；这个额外诊断不替代它们。工作流中的显式
`resource_diagnostics=true` 只运行标注的诊断作业，`acceptance_result=null`，不能据其绿色
判定完整矩阵通过。命令、原始 CSV 与参考 overlay 身份见 [benchmarks](../../benches/README.md)。

## 9. 适用边界

本流程覆盖 Qwen3-0.6B CPU 单机、离线单序列试运行。示例中的 4096 是配置值；
本轮独立序列和完整性能的最长已测输入为 2048 tokens，具体 cache 容量、线程及原始
样本以报告为准。更长上下文的预算与运行结果需要单独验证。

HTTP、stream、registry 热重载、queue/rate/metrics/health/shutdown 已有实现与限定服务
报告，见[交付核验](../architecture/qwen3-x86-delivery-audit.md)。当前服务实测为 native
Q4、并发 4、约 300 秒及 512-token 活跃流重载；不将其扩大为任意 profile、时长或并发的
生产 SLA。能耗仍标为未测量。


## 可选的 Q8_0 KV 缓存

在 CPU 上给 `quantinfer-cli generate` 或 `quantinfer-server` 添加
`--kv-cache-dtype q8_0` 可试用有损 KV 压缩。默认缓存仍为 F32。
该试验在三组短输入中超过数值误差上限，生产建议继续使用 F32。
每个头独立分块，头维度必须为 32 的倍数，暂不支持与
`--kv-page-tokens` 同用。权重量化与 KV 存储可独立选择。

每 32 个元素使用 32 个有符号字节和一个 F32 缩放系数。物理容量为 F32
的 28.125%，与 GGML 文件里的 Q8_0 权重布局不同。服务的 KV 配额包含缩放系数。
对于 16 个查询头、8 个 KV 头、128 维的 Qwen3，在启用 CPU SIMD
且有 AVX2 的主机上直接读取小块。其他路径按层解码为 F32，预检会为此保留工作区。
压缩可能改变生成结果，物理 KV 容量比例也不能直接用来估算进程 RSS。
整模型质量与性能结果见[逐项验收记录](../architecture/x86-optimization-progress.md)。
