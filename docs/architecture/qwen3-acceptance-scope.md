# Qwen3-0.6B x86 验收范围

当前真实 checkpoint 仅验收固定 revision 的 Qwen3-0.6B。以实际报告和执行源码
commit 判断覆盖范围；工作流绿色、准备阶段列出的 artifact 或其它 commit 的结果
均不能替代当前 commit 的测试记录。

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
它不是完整 36 组/2K 验收。完整验收需使用本修订之后的源码重新手动执行。
