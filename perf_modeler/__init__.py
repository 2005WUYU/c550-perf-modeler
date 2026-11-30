"""GPU 算子性能建模与辅助开发寻优平台 (Ahead-of-Development White-Box Performance Modeler).

核心输入：
1. 业务拆解出的统一 Kernel 四元组与参数化分层瓦片数据流图 (KernelSpec / P-HTDG)
2. 目标卡型由底层微探针实测拟合的硬件校准档案 (HardwareProfile, 严格标注 S0/S1/S2)

核心输出：
1. 当前底层工具链可兑现的最优耗时预测值 T_hat(sigma_hat)
2. 多硬件单元细粒度瓶颈归因 (BottleneckAttribution)
3. 锁定极值对应的具体 5 维正交实现策略配置簇 Top-K sigma_hat 及淘汰原因报告
"""

__version__ = "1.0.0"
