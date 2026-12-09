"""Explicit model-local adapter for torch_br's vendor-only eval shortcut."""
from contextlib import contextmanager
from types import MethodType


@contextmanager
def biren_eval_aten(model):
    """Route this model's Biren LayerNorm eval calls through the ATen interface.

    Use inside ``registered(...)``. This is an additional model adapter, not
    evidence that A1 alone intercepts torch_br's ``supa_layer_norm_eval``.
    Only the supplied model is changed; exit (including exceptions) restores it.
    Do not run the same model concurrently while its methods are being adapted.
    """
    import torch
    import torch.nn.functional as functional
    saved = []
    try:
        for module in model.modules():
            if not isinstance(module, torch.nn.LayerNorm):
                continue
            had_local = "forward" in module.__dict__
            local = module.__dict__.get("forward")
            original = module.forward

            def forward(self, input, _original=original):
                # 厂商 eval 捷径绕开 ATen；只把本模型的壁仞推理送回 ATen。
                if not self.training and input.device.type == "supa":
                    return functional.layer_norm(input, self.normalized_shape,
                                                 self.weight, self.bias, self.eps)
                return _original(input)

            saved.append((module, had_local, local))
            module.forward = MethodType(forward, module)
        yield model
    finally:
        for module, had_local, local in reversed(saved):
            if had_local:
                module.forward = local
            else:
                del module.forward
