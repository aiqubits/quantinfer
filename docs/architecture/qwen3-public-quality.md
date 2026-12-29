# Qwen3-0.6B 公开数据质量与 mixed precision 验收

本轮仅验收 x86 CPU 的固定 Qwen3-0.6B。协议在模型评分前冻结于
`tests/fixtures/qwen3-quality/protocol.json`：数据文件 URL、SHA-256、许可证、
样本顺序、分词、上下文、评分方式和门槛均由协议约束。它是小规模固定回归集，
不能作为完整 PIQA/WikiText 榜单或普遍模型精度结论。

PIQA 取作者发布的 validation 前 32 题，不筛选、不截断；按
`Question: {goal}\nAnswer:` 加空格开头的候选续文，以整段 teacher-forced
对数似然选择答案，同时记录按候选 token 数归一化的结果。验证 BPE 在拼接边界
不发生变化。WikiText-2 raw test 按原始行序（含空行）连接，取前 1025 tokens，
以八个 129-token 窗口、128-token 步长评分 1024 个目标，不在 EOS 提前终止。

独立参考使用固定 CPU Torch 2.11.0、Transformers 4.57.6、PyArrow 22.0.0，
F32/eager；对每个目标保存 F64 log-softmax NLL。模型源文件均核对固定摘要。
native QIF 的 F32、Q8_0、Q4_0、Q4_K、Q5_K、Q6_K 和 mixed 分别评分。
门槛为 F32 每 token NLL 误差 ≤0.003，所有变体困惑度/独立 F32 ≤1.25，
两种 PIQA 评分各最多损失 2 题。报告保留完整每 token 分数和逐题预测，
不能用文本生成结果替代质量检查。

Mixed 仅使用独立的 WikiText validation 前 512 tokens（8×64）收集 imatrix；
不使用 test 或 PIQA 的答案/评分来选择精度。候选为 Q4_K/Q5_K/Q6_K/Q8_0，
总逻辑 encoded payload 预算 1,584,921,856 bytes，其中固定 F32 参数
1,244,921,856 bytes，投影预算 340,000,000 bytes。此值是 payload 总和，
不是容器大小或 RSS 上限。有限搜索的默认 frontier/history 资源上限保持不变；
不可能预算与 frontier 耗尽必须报错且不发布模型或选择报告。

评分前验证 311 个 tensor，其中 115 个未量化参数与独立源摘要一致、196 个投影
符合声明；mixed 必须实际选出至少两种精度，真实 payload 总和必须等于优化器
报告并在预算内。SINGLE-none 与 PACKAGE-zstd 的所有 tensor、逐 token NLL
均要求精确一致。测试报告只有在容器和预算验证全部完成后才标记成功。

CLI `collect-imatrix` 另支持 JSONL `{"tokens":[...]}`，供冻结的原始 token 窗口
校准使用；继续支持字符串及 `{"text":"..."}`。拒绝 text/tokens 同时出现、
空序列、非法 ID 和越界 token，失败不发布输出。

`Qwen3 Public Task Quality` 在手动、每周和相关 PR 变更上执行独立参考与七个
变体作业，保留数据源摘要、imatrix 摘要、选择策略、失败日志与质量报告。
源码 commit、测试可执行文件、参考文件、模型及 tensor 摘要用于确定结果归属。

## Q4_K 网格拟合

首轮公开回归暴露了只用极值选择 affine 网格的质量问题：原 native Q4_K 的
困惑度比率为 1.964533，PIQA 原始/归一化正确数为 19/20，未通过冻结门槛。
生产端现在从三个固定范围起点进行有界最小二乘拟合；仅当包含两层 scale/min
量化的真实 F16 codebook 重建 SSE 降低时，才替换原 min/max 编码。优化不读取
任务题目、答案、留出评分或模型特定阈值，不改变 wire encoding。

本地固定回归中的修订 Q4_K 困惑度比率为 1.139501，正确数为 24/22，原门槛均
通过。原有 query 权重误差门禁也通过：max 0.02671814、mean 0.00198004，
分别低于 0.032/0.0025。25 项量化测试包含实际存储网格、subnormal、溢出和
shifted-distribution 的拟合改进。远端完整七变体仍需验证，尤其 mixed 必须用
新 provider 重新选择、发布及评分，不能转用旧 mixed 产物的质量结果。

## GGML Q4_0 与动态 Q8 的配对质量检查

[首次未校准测量](https://github.com/aiqubits/quantinfer/actions/runs/52072675952)
使用 GGML 输出行布局。独立 F32 参考的 PIQA 原始与按 token 归一化正确数分别为
22/32、23/32，动态 Q8 为 19/32、19/32。两项均超过最多损失两题的限制。
WikiText 困惑度从 52.352 变为 61.516，比值 1.175，满足 1.25 上限。
此结果覆盖权重与激活同时量化的组合，不能单独归因于激活。动态 Q8 仍为实验选项。

在同一份 GGUF 上分别用 F32 激活和 VNNI 动态 Q8 评分，使用以下两个手动任务。
第二个任务只用 WikiText 验证集生成权重重要性矩阵，评分仍使用冻结的测试集。
两份报告各自对独立 F32 参考执行原有门槛，任一失败都保留报告并使任务失败。
对照组为 `control.json`，动态 Q8 为 `task-quality.json`。比较前核对权重、
可执行文件、参考数据、指令集和线程数完全一致。

复用质量报告时，按 WikiText 每 128 个预测位置一次前向、每题的上下文分块以及
两个选项中长度大于一的续写重新计算总前向次数。长度为一的选项直接由上下文预测。
每次前向有 28 层共 196 个投影。仅严格 F32 KV 对照在每个中间上下文块少算
末层的五个投影。VNNI、显式 AVX2 动态 Q8 和 Q8_0 KV 的候选均需覆盖全部投影。
两侧分别核对严格、AVX2 和 VNNI 计数，质量测量期间 AMX 计数必须为零。

```sh
gh workflow run qwen3-task-quality.yml --ref main -f vnni_only=true
gh workflow run qwen3-task-quality.yml --ref main -f vnni_imatrix=true
```
