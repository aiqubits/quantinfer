# Qwen3 x86 验收证据快照

当前为未完成的交付快照，状态以 `manifest.json` 为准。原始报告保留实际源码 SHA；
`integration-2aea` 与 `candidate-9861a20` 是不同阶段，失败也单独保留。

日志保留原始字节，包括测试框架产生的行尾空格和结尾空行。不要用格式化工具重写这些文件；
`manifest.json` 中的摘要按原始文件计算。模型权重、可执行文件和较大的独立
sequence-reference 数组不在本目录；报告和 CI 产物表保留对应身份及复现入口。

`failures/awq-block986-local/acceptance.log` 与
`failures/awq-scale8e-local/acceptance.log` 的测试前缀带原始行尾空格；
这两份日志按摘要核验，其它文件继续进行正常的行尾空格检查。
`diagnostics/awq-down-scale/counterexample.f32` 是独立生成的 100 KiB 合成夹具，
不含真实 checkpoint 权重；对应说明与独立参考脚本一起保留。

在仓库根目录核验所有已列文件：

```sh
python3 - <<'PY'
import hashlib, json
from pathlib import Path
root = Path('docs/architecture/evidence/qwen3-x86-2026-12').resolve()
manifest = json.loads((root / 'manifest.json').read_text())
for record in manifest['files']:
    path = (root / record['path']).resolve()
    assert path.is_relative_to(root) and path.is_file()
    assert path.stat().st_size == record['bytes']
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == record['sha256']
print('verified', len(manifest['files']), 'files; status:', manifest['status'])
PY
```

完整远端工作负载的复算使用 `benches/workload_matrix.py`，指定原始 checkout
`e45eddd1c91d48fd24cdd892e56246b83ac0ac32` 和参考
`3c591e6704056afc9a070ac5d2977138a04b1419`。该脚本需在包含 #46 实现的代码树中运行；
它会校验四个分组、15/19 覆盖、全部 152 份进程报告/日志、三种 K 数值报告及冻结门槛。

后续 `candidate-d899f01/workload` 的原始 CI 数据以下载的 ZIP 原字节保存，
`containers-members.json` 另列每个内部文件的路径、大小与摘要，复核 JSON 单独保存。
这样保留完整原始样本并控制 PR 文件数；解包前须拒绝绝对路径、`..`、重复路径和符号链接。

后续 runtime 与本地失败快照使用确定性的 `report-bundle.zip` 和 `.members.json`，
每个内部文件保留原始字节与摘要。report-only bundle 的摘要与原始 API ZIP 摘要分别记录；
大体积独立参考数组在 sidecar 的排除表中保留大小、摘要及原始 API 产物 ID。
