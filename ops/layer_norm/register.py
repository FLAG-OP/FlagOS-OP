"""Scoped A1 registration; retain the Library for the entire test lifetime."""
from contextlib import contextmanager

# 注册不是数学计算，而是告诉 PyTorch：“这个设备上的这个操作，用我们的函数”。
# with registered(...): 内生效，离开作用域后销毁注册，避免影响后续测试。


@contextmanager
def registered(dispatch_key="CUDA"):
    import torch
    from ops.layer_norm.kernel.api import (
        native_layer_norm, native_layer_norm_backward,
    )
    library = torch.library.Library("aten", "IMPL", dispatch_key)
    # 同时替换前向和反向，模型训练时才能实际命中自研梯度。
    library.impl("native_layer_norm", native_layer_norm)
    library.impl("native_layer_norm_backward", native_layer_norm_backward)
    # aten.layer_norm's composite path consumes native_layer_norm; test both.
    try:
        yield library
    finally:
        library._destroy()
