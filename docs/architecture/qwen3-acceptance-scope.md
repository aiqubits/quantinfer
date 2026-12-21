# Qwen3-0.6B x86 验收范围

当前软件交付入口、Q8 后续与性能延期决策见
[软件 MVP 收口](qwen3-software-mvp-closeout.md)。下文保留 source77 的范围与实际
报告身份；新增证据目录分别记录 Q8 producer/main smoke，不把它们改称新的 full。

当前真实 checkpoint 仅验收固定 revision 的 Qwen3-0.6B。以实际报告和执行源码
commit 判断覆盖范围；工作流绿色、准备阶段列出的 artifact 或其它 commit 的结果
均不能替代当前 commit 的测试记录。

下述验收源码为 `77c4197`，已随 [PR #56](https://github.com/aiqubits/quantinfer/pull/56)
合入相同整树的 main `299284e`；其独立本地/云端完整性能、公开七变体、F16、三种高级
校准与手动 full 报告均已核验。实际 main 的本轮 Qwen smoke、三种校准与 CI 也已核验；
既有 SmolLM2 GPTQ 失败单独保留，Model Conformance 不记为全绿。文档发布与最终检查
通过 [PR #57](https://github.com/aiqubits/quantinfer/pull/57) 的实际记录闭合，源码边界见
[交付核验](qwen3-x86-delivery-audit.md)。

`Model Conformance` 的 main push 为 smoke；手动执行与定时执行为 full：

| 验收内容 | smoke | full |
| --- | --- | --- |
| 原生发布组合 | F32/Q8_0/Q4_0 × SINGLE/PACKAGE × none/zstd/lz4，共 18 组 | 再含 Q4_K/Q5_K/Q6_K，共 36 组 |
| 每组权重、模板、生成与 chunked KV 对照 | 311 个 tensor | 311 个 tensor |
| 独立 Transformers 多输入对照 | 英文、中文历史、thinking、256-token 长输入 | 同三种短输入、2048-token 长输入 |
| K GGUF 数值及 QIF parity | 三种 K × SINGLE-none/PACKAGE-zstd，共六组 QIF 对照 | 相同 |
| CPU dispatch parity | 不在此层执行 | F32/Q8_0/Q4_0 × 可用 x86 ISA × 请求 1/4 线程 × 短输入/256 tokens |

K 测试即时发布并清理 QIF，准备 manifest 的 `gguf` 字段不代表没有测试 QIF。
CPU dispatch 的长输入明确截到 256；不能把独立序列测试的 2K 覆盖套用到它。
ISA 和有效线程数按实际报告记录；未执行的 ISA 不算验收。

`tests/conformance/qwen3_scope.py` 在数值测试之后核验集合、重复项、成功标记、
源码 commit、checkpoint revision 和长输入长度，缺项即失败。`qwen3-scope.json`
记录真实覆盖范围与六份输入报告的 SHA-256。常规 CI 包含缺项、重复、旧 commit、
短输入和只有 GGUF 等反例。scope 校验只证明列出的数值门禁执行完整，性能、
公开任务质量、服务 soak 和校准算法仍分别依据各自的验收报告。

历史 `7bc22c5` 的手动运行是原生 18 组、256 tokens、六组 K QIF 对照；
它不是完整 36 组/2K 验收。`77c4197` 的
[原始手动 full](https://github.com/aiqubits/quantinfer/actions/runs/50618900184)已实际完成
36 组/2K 与 36 个 Scalar/AVX2/AVX512 CPU 数值记录，未改写历史运行的范围。
