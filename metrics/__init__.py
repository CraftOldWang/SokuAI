"""【metrics/ 指标层】
为训练器和采集器统一导出计数、标量记录和 CUDA 计时接口。
调用方可组合文件与 TensorBoard 输出，也可关闭采样。
"""

from .cuda_timer import CudaEventTimer
from .sink import (
    CompositeMetricSink,
    JsonlMetricSink,
    MetricSink,
    NoopMetricSink,
    TensorBoardMetricSink,
)

__all__ = [
    "CompositeMetricSink",
    "CudaEventTimer",
    "JsonlMetricSink",
    "MetricSink",
    "NoopMetricSink",
    "TensorBoardMetricSink",
]
