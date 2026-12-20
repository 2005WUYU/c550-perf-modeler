# 可以直接复用哪些上游代码

这是[开发交接](../../HANDOFF.md)的源码附录。2026-12-20 核对了 **13 个仓库、14 个固定提交、79 个文件**。NNFusion 的 ROLLER 和 Welder 取自不同提交。通过浅克隆、提交归档或逐文件下载核对实现，范围见[可复核清单](sources.tsv)。只阅读本轮新下载的代码。实际跑过的库与已引入的原件在[接入记录](README.md)中单列。

**怎样决定要不要直接用。** 先用现成库承担有明确定义的子问题。能独立提取的小模块保留原件、许可证和测试，把本地适配放在另一层。带目标卡常数、早停规则或不同计费口径的上游系统，先作为独立对照。如果两边给出不同的答案，先找最小反例解释分歧，再决定是否用它替换现有实现。

| 我们要解决的问题 | 上游能交付的部件 | 当前决定 |
|---|---|---|
| 两个索引是否逐点对应 | ISL 的整数关系运算 | 已接入可选前端，保留小域枚举作对照 |
| 循环排程能否实现、临时池要多大 | TileSight 周期排程和 BitBLAS BestFit | 已引入验证目录。前者跑合成图，后者含一份实际计划 |
| 能否低成本得到第二套设备实现 | TileLang 的 MACA 后端 | 优先做独立验证试验，尚未证明 C550 适配 |
| 哪些瓦片值得加入候选集 | BitBLAS 因子工具及 ROLLER 分层扩展 | 先做增量提案，保留旧候选，另算等预算成绩 |
| 多少地址重复、相隔多远 | ISL 投影和 TileSight 距离直方图 | 优先做 CPU 交叉检查，分开核验请求、命中与带宽 |
| 两条消息共用一段链路会怎样 | ASTRA-sim 的分析网络子模块 | 在多卡阶段复核争用机制，参数另测 |

## A. 最值得先验证的后端是 TileLang 的 MACA 实现

[主仓设备表](https://github.com/tile-ai/tilelang/blob/a7192ebc8c84e4f1daecd41bf9b805a66199a910/README.md#L131)指向 [tilelang-metax](https://github.com/tile-ai/tilelang-metax/blob/91534289b2161578109f2b647c08acfcc9b271e8/README.md#L131)。[后端注册](https://github.com/tile-ai/tilelang-metax/blob/91534289b2161578109f2b647c08acfcc9b271e8/tilelang/maca/backend.py#L107-L125)有编译与仅生成源码两条路径。[生成接口](https://github.com/tile-ai/tilelang-metax/blob/91534289b2161578109f2b647c08acfcc9b271e8/tilelang/maca/codegen.py#L8-L13)调用 FFI，[编译回调](https://github.com/tile-ai/tilelang-metax/blob/91534289b2161578109f2b647c08acfcc9b271e8/tilelang/maca/backend.py#L59-L104)连接 mxcc。[设备代码生成](https://github.com/tile-ai/tilelang-metax/blob/91534289b2161578109f2b647c08acfcc9b271e8/src/maca/codegen/codegen_maca.cc#L2600-L2608)还处理同步指令，可以用来核对等待点。它依赖[配套 TVM 子模块](https://github.com/tile-ai/tilelang-metax/blob/91534289b2161578109f2b647c08acfcc9b271e8/.gitmodules)，复制一份 Python 文件无法独立运行。

[目标定义](https://github.com/tile-ai/tilelang-metax/blob/91534289b2161578109f2b647c08acfcc9b271e8/src/maca/runtime/maca_target_kind.cc#L44-L89)里的默认架构 xcore1000 和波宽 64 与 C550 画像一致。但表中只列 C500 和 C600，且[检测代码](https://github.com/tile-ai/tilelang-metax/blob/91534289b2161578109f2b647c08acfcc9b271e8/tilelang/contrib/mxcc.py#L154-L181)找不到 MACA 时也可能返回默认架构。当前环境可见 mxcc 与 tilelang 0.1.9，本地该包的设备分发源码里未看到同一条 MACA 路径。包名、默认架构都不足以证明能在目标卡运行。

**最小验证步骤**

1. 隔离版本与依赖，记录提交、子模块、目标、编译器和选项。复用一个已有数值通过的归约计划，再选同一收缩的两种布局。向后端提供已封存的数学和调度，关闭自动选优。
2. 先用 `build_maca_without_compile` 路径检查生成源码。对照索引与尾块、线程到地址映射、加载宽度、暂存和等待点。若映射不一致，记录为另一个实现。
3. 编译后核对机器码、寄存器、溢出与实际驻留。借卡先验数值，再同协议计时。若只能生成另一个实现，仍可比较代码质量，不能把其耗时记到原计划名下。实验放在验证目录，离线预测继续只依赖 CPU。

## B. 前端可以直接用数学库，TVM 适合独立核对

已有的 [affine_folds.py](../../src/gpu_perf_sim/analysis/affine_folds.py) 通过 [islpy](https://github.com/inducer/islpy/blob/964fbd4e8fac6879d33826deaa71e9fb37ae3220/pyproject.toml) 使用 ISL 的[反转](https://github.com/inducer/isl/blob/6c2b19a0405759f4d31bf48b73492be4a2b1d813/include/isl/map.h#L330)、[关系复合](https://github.com/inducer/isl/blob/6c2b19a0405759f4d31bf48b73492be4a2b1d813/include/isl/map.h#L372)及[相等检查](https://github.com/inducer/isl/blob/6c2b19a0405759f4d31bf48b73492be4a2b1d813/include/isl/map.h#L616)。把表达式翻译为关系、识别可抽出的归约、保持原求值顺序都由本项目负责。源码版本跟随绑定的子模块，已安装轮子的具体构建仍需单独记录。

TVM v0.20.0 的 [TE 检查](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/src/te/operation/compute_op.cc#L175-L229) 要求归约位于计算顶层。[TIR 公共子表达式消除](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/src/tir/transforms/common_subexpr_elim.cc#L69-L100) 排除含缓冲读取或调用的候选。因此 `X[i,j] / sum_k abs(X[i,k])` 需要先自动生成分母绑定。绑定数不决定核数，也不决定中间量是否写回显存。

**下一个小例子**　将列 j 分成 `(j//16, j%16)`，按 128 列、127 列、反序和广播分别测试。[迭代映射检查](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/python/tvm/arith/iter_affine_map.py#L92-L156)需显式要求双射。127 列的最后一个位置是填充点，[填充谓词](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/src/tir/ir/index_map.cc#L117-L151)为真时必须屏蔽。反序可能可逆，却不能按原位置读取。用小域枚举和 ISL 分别对照。双射也不能证明浮点重排合法。TVM 需要匹配的 [Python 绑定](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/python/tvm/_ffi/base.py#L56-L81)与 [C++ 实现](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/src/arith/iter_affine_map.cc#L1516-L1523)。

## C. 直接拿候选生成工具，独立评估排序

- [ROLLER 的分块表示](https://github.com/microsoft/nnfusion/blob/a87b05c80c834db06aaa890d2ed4e364bc62eba4/artifacts/roller/config/rtile.py#L1-L34)依赖 TVM TE。[策略检查](https://github.com/microsoft/nnfusion/blob/a87b05c80c834db06aaa890d2ed4e364bc62eba4/artifacts/roller/policy/ConstructionPolicyRT.py#L25-L51)在 use_tc 路径把数量乘 32 并用 512 限制线程数。照搬会让另一架构的假设进入可行性判断。
- [Welder](https://github.com/microsoft/nnfusion/blob/7d1e71ea2b5acedd7e87be572523a8cbf1fc4e82/python/welder/policy/default.py#L34-L93) 和 [BitBLAS](https://github.com/microsoft/BitBLAS/blob/1082fbf670f8d2d9bc17ebd48bffb042acb7e957/bitblas/base/roller/policy/default.py#L37-L95) 按 `(traffic + 1) * num_wave` 排队，有访问数和 top-k 限制。这里的 wave 指线程块分批执行的批次，和每波 64 线程是两个概念。这类规则可以独立选方案，不能认证未考察的方案均较差。
- [BitBLAS 的因子工具](https://github.com/microsoft/BitBLAS/blob/1082fbf670f8d2d9bc17ebd48bffb042acb7e957/bitblas/base/roller/policy/common.py#L1-L56)仅依赖 NumPy 和 typing，可先拿来生成分块建议。同文件的连续访问估计没有起始偏移。32 个连续 FP32 数在 128 B 扇区下，偏移 0 与 4 B 分别触及 1 和 2 个扇区，形状完全相同。

**验证方法**　先冻结原集合 A。把建议按指令原子对齐，保留非整除和尾块方案，取并集 B。检查 A 中每个合法签名仍在 B。先比较相同候选下的排序，再固定评分器比较 A 和 B 的全量与等预算结果。新增候选是否真正可执行、是否改善实测选择损失要另列。只通过枚举计数不能判断价值。

## D. 两个独立问题，访问了多少和多久再用

**先核地址。** Warpspeed 的[波内读取](https://github.com/te42kyfo/warpspeed/blob/5f835bf84659f6dc5afc14b0bba765073c28c533/warpspeed/griditeration.py#L304-L309)取 32 线程，[ISL 投影](https://github.com/te42kyfo/warpspeed/blob/5f835bf84659f6dc5afc14b0bba765073c28c533/warpspeed/volumes_isl.py#L82-L100)使用除以 4 的索引并限制 z 方向遍历量，[访问提取](https://github.com/te42kyfo/warpspeed/blob/5f835bf84659f6dc5afc14b0bba765073c28c533/pystencils/pystencilswarpspeedkernel.py#L16-L32)跳过条件节点。这些具体实现无法直接覆盖本项目里的波宽、尾块和掩码。可用现有 islpy 根据实际步长、条件、起始位偏移和扇区宽度独立枚举。每波每条指令分别去重再求和，得到请求量。相同地址集合在一批 CTA 内取并集，得到不同扇区量。两者都不能直接当作 HBM 读取量。

**再核复用。** [TileSight 距离接口](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/cache/api.py#L14-L23)计算[两次访问间的去重距离](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/cache/tile_reuse_distance.py#L63-L88)。[X、Y、Y、X](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/tests/test_cache_phase2_distinct.py#L34-L75) 中，两次 X 间只计一个 Y。先对固定顺序、未采样的访问序列核对直方图，明确计量单位。上游[缓存默认值](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/cache/ir.py#L467-L493)含 8 路和 128 B，实际映射、替换与并发要另验。本轮尚未引入缓存模块。

[本地反例](../plan_check/r3/folds/read_paths.csv)中 `rows_b` 的三个候选各自的请求量和估计填充量相同。即使去重正确，也需要解释为什么带宽模型估算的一项服务时间超出整个核的实测时间。独立补测跨度、工作集和缓存状态，比先改命中率更能区分原因。

## E. 通信先比共享链路，再谈多机

ASTRA-sim 提供[无争用路径](https://github.com/astra-sim/astra-sim/blob/4ce9ecfe746a3ee5fe47559a11d91644d641fa7f/astra-sim/network_frontend/analytical/congestion_unaware/CongestionUnawareNetworkApi.cc#L65-L77)和[带争用路径](https://github.com/astra-sim/astra-sim/blob/4ce9ecfe746a3ee5fe47559a11d91644d641fa7f/astra-sim/network_frontend/analytical/congestion_aware/CongestionAwareNetworkApi.cc#L65-L78)。后者先求路由，再交给[独立网络子模块](https://github.com/astra-sim/astra-sim/blob/4ce9ecfe746a3ee5fe47559a11d91644d641fa7f/.gitmodules)。子模块中，链路忙时[排队](https://github.com/astra-sim/astra-network-analytical/blob/e8c5119f8d5a690b955e25c37a74359f23ac64cc/congestion_aware/network/Link.cpp#L52-L74)，并将[链路释放与下一跳到达](https://github.com/astra-sim/astra-network-analytical/blob/e8c5119f8d5a690b955e25c37a74359f23ac64cc/congestion_aware/network/Link.cpp#L91-L134)分为两个事件。序列化结束后链路可服务下一条消息，前一条消息可能还在传播。

**第一个对照**　固定消息大小、带宽和传播时延，比较单流、两条不相交路径和两流共享一条有向边。按链路 ID 对照流量、排队和完工时间。再引入相同端点的平行链路，验证是否错误合并。通信核占用、端口、协议、机内转发与跨机 RoCE 仍需各自的设备或网络证据。外部模型的一致性只能帮助检查机制。

## F. 复核版本、许可和文件

[清单](sources.tsv)每行保留仓库、完整提交、相对路径、字节数、SHA-256 和固定源码网址。它描述此次重点核查的文件，不包含完整依赖树。已把仓内 TileSight 的求解器、测试、许可证以及 BitBLAS 的分配器、许可证共五个文件与上游逐字节核对，均一致。

- [ISL](https://github.com/inducer/isl/blob/6c2b19a0405759f4d31bf48b73492be4a2b1d813/LICENSE)、[islpy](https://github.com/inducer/islpy/blob/964fbd4e8fac6879d33826deaa71e9fb37ae3220/pyproject.toml#L13-L18)、[BitBLAS](https://github.com/microsoft/BitBLAS/blob/1082fbf670f8d2d9bc17ebd48bffb042acb7e957/LICENSE)、[ROLLER 所在快照](https://github.com/microsoft/nnfusion/blob/a87b05c80c834db06aaa890d2ed4e364bc62eba4/LICENSE)、[TileSight](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/LICENSE)、[ASTRA-sim](https://github.com/astra-sim/astra-sim/blob/4ce9ecfe746a3ee5fe47559a11d91644d641fa7f/LICENSE) 及[网络子模块](https://github.com/astra-sim/astra-network-analytical/blob/e8c5119f8d5a690b955e25c37a74359f23ac64cc/LICENSE)有 MIT 声明。对具体拷贝仍需检查文件头和第三方依赖。
- [TVM 许可](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/LICENSE)及 [NOTICE](https://github.com/apache/tvm/blob/1c60502cfba5ca4ed948e07bf6c064426418187d/NOTICE)列明 Apache 2.0 及相关第三方说明。[TileLang](https://github.com/tile-ai/tilelang/blob/a7192ebc8c84e4f1daecd41bf9b805a66199a910/LICENSE)和 [MetaX 分支](https://github.com/tile-ai/tilelang-metax/blob/91534289b2161578109f2b647c08acfcc9b271e8/LICENSE)各有许可原文，后者注明修改来源。引入时按实际提交保留相应声明。
- 本次未在 [Welder 的提交树](https://api.github.com/repos/microsoft/nnfusion/git/trees/7d1e71ea2b5acedd7e87be572523a8cbf1fc4e82?recursive=1)和 [Warpspeed 的快照](https://github.com/te42kyfo/warpspeed/tree/5f835bf84659f6dc5afc14b0bba765073c28c533)中找到可据以直接移植的许可文件，先仅比较方法。[旧 pystencils](https://github.com/mabau/pystencils/blob/48a2b983b1dc3f40ce050b60c7f90b3c8f0b81c1/pyproject.toml#L13-L23) 与[迁移后的仓库](https://github.com/lssfau/pystencils/blob/d432d7470969c64990fd37ca068b9d97963a6f88/pyproject.toml#L13-L14)标记分别为 AGPLv3+ 和 GPL-3.0-or-later。具体分发条件要独立核对，可参阅 [GitHub 的许可说明](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)。

从 `gpu_perf_sim/` 执行下面的示例可重新下载一份原件到内存核对，不导入或执行下载的模块。

```bash
python3 - <<'PY'
import csv, hashlib, urllib.request
with open("validation/upstream/sources.tsv", encoding="utf-8") as f:
    rows = csv.DictReader(f, delimiter="\t")
    row = next(r for r in rows if r["group"] == "metax" and r["path"] == "tilelang/maca/backend.py")
url = "https://raw.githubusercontent.com/{repository}/{commit}/{path}".format(**row)
with urllib.request.urlopen(url, timeout=30) as response:
    data = response.read()
if len(data) != int(row["bytes"]) or hashlib.sha256(data).hexdigest() != row["sha256"]:
    raise SystemExit("文件与清单不符")
print(row["url"], len(data))
PY
```
