# 用 BitBLAS 的 BestFit 复核临时内存

[Microsoft BitBLAS v0.1.0](https://github.com/microsoft/BitBLAS/tree/1082fbf670f8d2d9bc17ebd48bffb042acb7e957) 的两个文件原样保留在此，分别为 [bitblas/base/roller/bestfit.py](https://github.com/microsoft/BitBLAS/blob/1082fbf670f8d2d9bc17ebd48bffb042acb7e957/bitblas/base/roller/bestfit.py) 和 [根目录 MIT 许可证](https://github.com/microsoft/BitBLAS/blob/1082fbf670f8d2d9bc17ebd48bffb042acb7e957/LICENSE)。源文件的 Git blob 分别为 `ad8ec20a8ab765ef95398368cd0198bee7c51f0b` 和 `9e841e7a26e4eb057b24511e7b92d42b257a80e5`。每次运行本地脚本都会核对 [SHA256SUMS](SHA256SUMS)。

这个版本中 `Block` 和 `BestFit` 两个类的 Python 抽象语法树与 [Welder 的论文代码](https://github.com/microsoft/nnfusion/blob/7d1e71ea2b5acedd7e87be572523a8cbf1fc4e82/python/welder/bestfit.py) 一致。比较仅取这两个类，忽略注释、文件级文档和源码位置。本实验复用 BitBLAS 的独立分配器，无需安装 BitBLAS、TVM 或 GPU 工具链。

## 运行

在 `gpu_perf_sim` 目录执行。轻量版首次运行前请用 `python3 profiles/restore.py` 还原画像。

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python3 validation/upstream/bitblas/compare.py
```

[compare.py](compare.py) 用 C550 v1.3 画像下沉 9 × 256 的 FP32 逐行求和，取一个合法的两路分段归约计划。它的两个核通过临时内存交换部分和，18 个 FP32 元素的 72 字节在下沉后已经对齐到 128 字节。脚本先交叉检查模拟器的合法性与预测两条路径对活跃字节的计算，再把计划中的 `temporary_allocations` 逐条交给上游分配器。后三行是使用同一生命周期格式的合成对照。

| 输入 | 同时活跃字节峰值 | 128 B 对齐的池容量 | 256 B 对齐的池容量 |
|---|---:|---:|---:|
| 下沉的两路归约 | 128 | 128 | 256 |
| A 释放后再申请 C | 256 | 256 | 256 |
| 先申请 A、B，A 释放后申请 C | 384 | 512 | 512 |
| 将起始申请顺序换成 B、A | 384 | 384 | 512 |

A、B 各 128 字节，C 为 256 字节。对齐为 128 B 时，第三行的 A 释放后在 B 前方留下一个 128 字节的空洞，无法放入 C，池需增长到 512 字节。第四行空洞在池尾，可以原地扩展。换成 256 B 对齐后 A 对应的空洞已经足够容纳 C。

两个对齐值是实验假设。脚本按单设备、无别名、正字节、非空整数半开区间重放，同一时刻先释放再按声明顺序申请，不移动活跃块。对别名、字符串事件或瞬时分配直接拒绝。活跃字节峰值与具体内存池的容量回答不同问题。这组结果不代表 C550 驱动实际分配量或计时，生产模拟器不调用此实验。
