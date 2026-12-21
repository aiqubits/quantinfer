# Qwen3-0.6B / x86 软件 MVP 交付入口

本阶段固定为 **Qwen3-0.6B Dense / Linux x86_64 CPU**。模型 revision 为
`c1899de289a04d12100db370d81485cdf75e47ca`，逐文件校验和见
[模型清单](../../model-zoo/manifests/qwen3-0.6b.json)。原通用 MVP 附件与
[QIF v2 方案](../formats/qif-v2-final-plan.md)是需求对照材料；当前范围由用户指定。
既有其它模型、ARM、可选后端和绑定的软件回归保留，不新增 checkpoint 或厂商硬件验收。

2026-12-21 用户明确：性能波动只记录，实际环境具备后再优化。本阶段继续完成软件
功能、证据与交付说明；这不将原始性能失败改记为通过，也不改变任何原始门槛。

## 源码、版本和构建

已验收模型代码基线为 main `ff0ea010c23348befcdd34a067d777e8f2cdac95`
（tree `3eab2cb77c61a239ae35568d1b9b6f8ad272a9db`），包含已合入的
[Q8 PR #58](https://github.com/aiqubits/quantinfer/pull/58)与
[CI 修复 #59](https://github.com/aiqubits/quantinfer/pull/59)。
Q8 producer `a26b88c19a8275e9d2c1d0ada0c0546de3ca4074` 与该 main 的 483 个
执行、模型、数值测试和原模型/benchmark 协议文件逐字节一致；证据保留各自 producer
和实际 checkout，不能将旧报告改名成文档提交的模型验收。

[PR #61](https://github.com/aiqubits/quantinfer/pull/61)纠正合成 conformance 入口；
[PR #62](https://github.com/aiqubits/quantinfer/pull/62)增加离线证据清单校验。
这些交付工具及本页的最终 head、merge 和实际 main CI 以对应 PR/check 记录为准，
本页不预填自己的未来提交或检查结果。部署应固定实际审查批准的 commit，并记录
构建 feature、程序摘要和模型摘要。

| 项目 | 当前值或范围 |
| --- | --- |
| Rust workspace / Python 包版本 | `0.1.0`；版本声明不等于已发布到外部分发渠道 |
| C ABI | `quantinfer_abi_version()` 返回 `1`；不是包 SemVer 或 QIF wire version |
| Rust toolchain | `1.99.1`，以仓库 `rust-toolchain.toml` 为准 |
| 默认构建 | `--release --locked`，CPU Scalar；CPU SIMD 是可选 feature |
| SIMD 构建 | CLI 用 `--features cpu-simd`；converter 用 `--features quantinfer/cpu-simd`，分别记录实际 ISA 与线程 |
| 模型输入 / 默认发布 | 单文件或分片 SafeTensors 转原生 QIF；GGUF 兼容入口保留 |
| 正式发布 | 本轮不创建 release/tag、不上传二进制或模型权重 |

## 软件功能与实际验收范围

| 能力 | 本阶段证据与边界 |
| --- | --- |
| IR、descriptor、manifest、provider/capability | 已有实现与软件契约；不支持的模型配置和强制能力要求明确拒绝 |
| Qwen3 推理与模板 | GQA、Q/K norm、RoPE、KV、EOS、确定性生成及官方模板；不支持 MoE、sliding-window 或 custom RoPE scaling |
| 原生 QIF / GGUF | F32、Q8_0、Q4_0 与三种 K；SINGLE/PACKAGE、none/zstd/lz4 的覆盖按报告区分 |
| 实际 main 模型 smoke | 18 组原生发布、256-token 独立长输入、六组 K QIF 对照；CPU 配置矩阵及 heap 在该层未执行 |
| Q8 producer 完整 workload | 15 产物 / 19 用例 / 152 原始进程；三种 K 数值实际为 12/8/12 行，各自 ISA 集合保留，不拼成全 ISA 矩阵 |
| 较早 full conformance | 36 发布组合、独立 2K、CPU 配置与 heap 证据见其原始 source77 报告；不称作新的 main full 运行 |
| 公开质量与混合精度 | 7 变体各 2433 NLL token / 32 PIQA；311 tensor 与 mixed196 投影预算，只覆盖固定回归集 |
| GPTQ / AWQ / AutoRound | main 三算法各 311 源 tensor、196 投影、6 留出、两容器及预算拒绝；保持原校准/留出、参数及质量门槛 |
| 内存、F16 KV、服务 | 八条 heap、原 F32 权重/F16-KV 的四数值/九进程、约 300 秒 native Q4 服务及活跃流重载；不是总 RSS 上限或生产 SLA |
| Studio、registry/profile/package、LoRA、绑定 | 保留已实现的软件路径与回归；不扩大为其它 checkpoint/硬件的新增验收 |

原方案 40 项对照及 38 项限定实现/验证、两项范围排除的详细来源，见
[冻结交付复核](qwen3-x86-delivery-audit.md#40-项对照明细)。上述清单不以文件存在、
工作流名称、ignored 或 skipped 数量代替真实验收。

## 证据入口与三种检查

1. **合成检查**：`cargo run --locked -p quantinfer-xtask -- conformance-synthetic`。
   旧名称 `conformance` 兼容；两个入口均明确真实模型未执行。
2. **离线证据清单**：执行下列命令，校验来源、483 个文件和审计报告摘要，以及九类
   必需证据。它不运行模型、不重做数值审计、不认证远端产物，也不替代交付 PR/main CI。
3. **真实模型验收**：按[开发指南](../developer-guide/README.md#real-qwen3-acceptance)
   调用现有 Qwen-only full workflow，核对实际 headSha、原始报告及
   [smoke/full 范围](qwen3-acceptance-scope.md)。新推理改动仍需对应原始模型验收。

```sh
python3 scripts/acceptance_summary.py \
  --manifest docs/architecture/evidence/qwen3-software-mvp-2026-12/manifest.json \
  --output /tmp/qwen3-software-evidence-summary.json
```

输出的 `required_review_outcomes=passed` 只表示九类已审计软件证据完整且通过。
`all_recorded_checks_passed=false` 保留全部记录并非全绿的事实。证据缺失、错误来源或
模型执行文件变化会使校验失败；不得仅更新摘要来冒充新的模型验收。
原始审计 JSON、范围和摘要见[证据目录](evidence/qwen3-software-mvp-2026-12/README.md)。

## 保留失败与延期事项

| 项目 | 记录与处理 |
| --- | --- |
| [Attention PR #60](https://github.com/aiqubits/quantinfer/pull/60) | 草稿、未合入，优化延期；原云端 18/19，current decode spread `1.2814 > 1.25`。独立本机 17/19 的 current/reference 波动也保留，根因未证实 |
| 可对照 CPU 性能分母 | 同机 llama.cpp 对照、独占 x86 与可靠频率/硬件计数观测待实际环境；不借历史 token parity 声称性能相当 |
| 既有 SmolLM2 GPTQ | 保留 KL `0.6397892039456728` / Top-10 `5`；范围外，不宣称修复，原整条 Model Conformance 仍为 failure |
| 未测范围 | 能耗、更大 checkpoint、其它厂商硬件、新的量化/KV 组合和更长上下文均不预记验收成功 |

软件阶段的收口条件为：上述限定功能与证据可追溯，三个收口 PR 的最终软件检查及
实际 main 检查完成，运行手册与支持范围准确。性能优化延期不阻塞这一软件阶段；
它也不授予 PR #60 合入资格。正式分发与后续性能迭代分别安排。

CLI 操作见[运行手册](../user-guide/qwen3-production-runbook.md)，HTTP、队列与重载
入口见[服务 README](../../apps/quantinfer-server/README.md)，能力说明见
[模型支持](../model-support/README.md)与 [CPU backend](../../backends/cpu/README.md)。
