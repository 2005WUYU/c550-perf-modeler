# 离线检查两条设备代码生成路径

本机的 **mcTile 辅助函数与 mcTriton 能编出 xcore1000 设备代码**。独立安装的 **TileLang 0.1.9 缺少 MetaX 后端**。两条命令互相独立，均在 `gpu_perf_sim/` 运行。预测器不依赖这两个编译器。

## TileLang 的静态检查

```sh
python -I -B validation/tilelang_probe.py tilelang
```

此命令只读安装包，不加载 TVM。当前输出为 `missing_metax_components`。本机安装包缺少 `maca/backend.py`、`maca/codegen.py`、`contrib/mxcc.py`。其 `libtilelang.so` 可见 C、C++、CUDA、CuTeDSL 相关生成入口字符串，未见 [MetaX 分支的源码生成接口](https://github.com/tile-ai/tilelang-metax/blob/91534289b2161578109f2b647c08acfcc9b271e8/tilelang/maca/codegen.py#L8-L13) 所需的 `target.build.tilelang_maca_without_compile`。单独复制 Python 注册文件仍缺少底层实现。后续可在隔离环境取得[配套构建](upstream/SOURCE_REVIEW.md#a-最值得先验证的后端是-tilelang-的-maca-实现)后再试。即使静态检查返回 `present_unverified` 也仍需实际生成源码。

## 用 mcTile 与 mcTriton 对照同一行归约

```sh
for width in 515 1536 3072; do
    python -I -B validation/tilelang_probe.py mctile --width "$width" --show-ir
done
```

用 [框架实验](framework/forecast.py) 的两种算术顺序构造一个独立的单核融合实现。每个程序块处理连续 FP32 输入的一行，按 2 的幂次补齐并屏蔽越界读取。调用已安装的 `maca-tile 1.0.1+metax3.8.0.7` 的 `cuda.tile.bid` 与 `cuda.tile.sum`，其余操作与编译复用 `triton 3.6.0+metax3.8.0.7`。未使用 `cuda.tile.launch`。编译子进程使用临时缓存、空设备可见列表与显式目标 `GPUTarget("maca", 80, 64)`。[设备镜像解析器](../src/gpu_perf_sim/validation/plan_check/backend.py) 核实 xcore1000 ELF 内的 MetaX 元数据和核入口。输出含版本、设备镜像与 TTIR 摘要，去掉 `--show-ir` 可省略完整中间代码。TTIR 中有本地源文件路径，移动目录可能改变摘要。

实测六次离线编译均成功。TTIR 中 `sum(-abs(x))` 在归约前逐元素取负，`-sum(abs(x))` 在归约后取负。每行两个实现的资源计数相同，设备镜像摘要不同。每块 4 波，每波 64 线程，静态共享与私有内存字段均为 0。

| 每行列数 | MT 寄存器 | ST 寄存器 | 动态共享字节 |
| ---: | ---: | ---: | ---: |
| 515 | 14 | 16 | 16 |
| 1536 | 20 | 14 | 16 |
| 3072 | 30 | 14 | 16 |

此对照只回答编译器能否接收这两种写法，以及它为每种写法分配了什么资源。未启动设备、检验数值、测量时延或确认框架采用这种融合。资源计数相同不能推出耗时相同。两种写法在全零行的有符号零等情形还需按数值契约单独核对。
