# 大 GGUF 的有界转码

`quantinfer-convert from-gguf` 使用 seekable `GgufTranscoder`，不再整文件读入。
控制区解析复用已有 GGUF 校验器，前缀从 64 KiB 增至最多 64 MiB；可能预读
一部分 payload，解析后释放前缀。随后逐 tensor seek/read，保留 dtype、逻辑
坐标、GGML output-row、历史 Q4 packing、metadata 和 alias 检查。

SINGLE 的 encoded payload 写到临时文件，完成后以 no-clobber 发布；PACKAGE
逐 shard 写入暂存目录，完整校验后发布。转码仍可能同时持有两个完整 tensor
用于 alias 比较，并需要控制区和 codec 工作区；内存随最大 tensor 而非整个
GGUF 大小增长。输入文件须在整个转换期间保持不变。此变更不改变 GGUF runtime
loader 的整文件策略，也不声称任意单 tensor 都能在固定小内存中转换。

格式测试覆盖八种编码、两种非方阵布局、三 codec 和两 profile，与原 owned
导入逐字节比较；包含 legacy Q4、重复 tensor 与增长头部/截断反例。
`tests/conformance/gguf_streaming.py` 生成九个 32 MiB tensor（约 288 MiB），
在 160 MiB Linux 地址空间上限下执行六种转码及完整 verify。末 tensor 逻辑重复
第一项，以覆盖 alias 的二次读取。截断和非有限值输入必须失败且不发布产物。

常规 CI 单独执行该资源门禁并上传 JSON 与原始日志；真实 Qwen3-0.6B 的大文件
验收另保留源摘要、输出摘要与数值门禁，不能以合成 fixture 替代模型质量。

本批本地另实际转码 3,011,880,512-byte 的 Qwen3-0.6B F32 native GGUF，
在 2 GiB 地址空间限制下完成 SINGLE-none 发布及 verify；GNU time 记录峰值
RSS 675,432 KiB。输出 SHA-256 为
`c3184a0286289ae3b1e5107d3562615faf15035f1670a83613c0d23abac76c44`，
与已经通过独立 2K logits/token/KV 门禁的直接 SafeTensors→QIF 文件逐字节一致。
这项真实大文件记录只覆盖所列 F32/native/SINGLE-none；其余 codec/profile
的资源边界依据上述合成六组合测试，不能转记为真实模型全组合测量。
