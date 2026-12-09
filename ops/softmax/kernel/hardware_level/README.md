# 壁仞 SUPA 实现

`softmax.su` 是独立前向和输入梯度内核，使用 FP32 算术。
Python 桥接显式转换为 BUFFER_ANY 布局，并同步 PyTorch 与 SUPA 默认流。
FP16/BF16 数据在设备上转换，计时包含这些成本，不采用 CPU 计算回退。

在 `biren-kernel-dev:v1` 中运行：

```bash
source /usr/local/birensupa/sdk/latest/scripts/brsw_set_env.sh
mkdir -p /data/softmax-three-20261028/build
cd /data/softmax-three-20261028/build
brcc -O2 -fPIC --supa-gpu-arch=br100 -std=c++17 \
  /data/softmax-three-20261028/code/ops/softmax/kernel/hardware_level/softmax.su \
  -c -o softmax.o
brcc --supa-link --supa-gpu-arch=br100 -shared softmax.o -o libbishe_softmax.so
export BISHE_SOFTMAX_BIREN_LIBRARY=/data/softmax-three-20261028/build/libbishe_softmax.so
```

当前 SDK 仅有 br100 设备库，不添加未安装的多架构目标。
内核采用2幂数量的线程块和显式网格步进，以处理本轮实测发现的非对齐
启动数量未完全写回问题。未修复版本及诊断日志独立保留。

寒武纪与昆仑芯使用各自 Triton 实现，不调用这份动态库。
