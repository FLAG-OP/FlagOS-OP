# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""A1 backend-only registration; select the kernel backend by platform.

Public package entry keeps one ``register_a1``. Platform runtimes (torch_npu,
torch_xmlir, PPU stack, Triton) are imported only for the selected platform, so
importing ``ops.scatter_`` and choosing one platform does not load the others.
"""
import importlib

import torch

# platform -> (kernel module, accepted dispatch keys, probe kind)
_SPECS = {
    "p800-kunlunxin": ("p800_kunlunxin", ("CUDA",), "p800"),
    "p800-kunlunxin-gems5": ("p800_kunlunxin", ("CUDA",), "p800"),
    "ascend910": ("ascend910", ("AutogradPrivateUse1", "PrivateUse1"), "ascend"),
    "ascend": ("ascend910", ("AutogradPrivateUse1", "PrivateUse1"), "ascend"),
    "thead-ppu": ("thead_ppu", ("CUDA",), "thead"),
    "thead-ppu-sail161": ("thead_ppu", ("CUDA",), "thead"),
}
_PLATFORM_CACHE = None


def supported_platforms():
    return tuple(_SPECS)


def _probe(kind):
    """Device probe that imports only the selected platform runtime."""
    if kind == "p800":
        try:
            import torch_xmlir  # noqa: F401  XPU presented as cuda
        except Exception:
            return False
        return torch.cuda.is_available()
    if kind == "ascend":
        try:
            import torch_npu  # noqa: F401
        except Exception:
            return False
        return hasattr(torch, "npu") and torch.npu.is_available()
    if kind == "thead":
        from common.thead import is_available
        return is_available()
    raise ValueError(f"scatter_: unknown probe kind {kind!r}")


def _kernel_module(platform):
    """Import only the selected platform's kernel module."""
    module, _, _ = _SPECS[platform]
    try:
        return importlib.import_module(f"{__package__}.kernel.{module}")
    except (ImportError, TypeError):
        return importlib.import_module(f"ops.scatter_.kernel.{module}")


def resolve_platform(platform=None):
    """Resolve an explicit platform or infer it with minimal runtime imports."""
    global _PLATFORM_CACHE
    if platform is not None:
        if platform not in _SPECS:
            raise ValueError(
                f"scatter_: unsupported platform {platform!r}; "
                f"known={supported_platforms()}")
        return platform
    if _PLATFORM_CACHE is not None:
        return _PLATFORM_CACHE
    import importlib.util
    if importlib.util.find_spec("torch_xmlir") is not None:
        try:
            import torch_xmlir  # noqa: F401
            if torch.cuda.is_available():
                _PLATFORM_CACHE = "p800-kunlunxin"
                return _PLATFORM_CACHE
        except Exception:
            pass
    if importlib.util.find_spec("torch_npu") is not None:
        try:
            import torch_npu  # noqa: F401
            if hasattr(torch, "npu") and torch.npu.is_available():
                _PLATFORM_CACHE = "ascend910"
                return _PLATFORM_CACHE
        except Exception:
            pass
    if _probe("thead"):
        _PLATFORM_CACHE = "thead-ppu"
        return _PLATFORM_CACHE
    raise RuntimeError(
        "scatter_: unable to infer platform; pass platform= explicitly")


def register_a1(dispatch_key=None, counter=None, impl="triton", platform=None):
    if impl != "triton":
        raise ValueError("scatter_: only impl='triton' is available")
    platform = resolve_platform(platform)
    _, keys, kind = _SPECS[platform]
    if dispatch_key is not None and dispatch_key not in keys:
        raise ValueError(
            f"scatter_: platform {platform!r} expects dispatch key {keys}, "
            f"got {dispatch_key!r}")
    if not _probe(kind):
        raise RuntimeError(
            f"scatter_: {platform} required device is not available")

    kernel = _kernel_module(platform)

    def _invoke(self, dim, index, src):
        if kind == "ascend":
            # Autograd key: the dispatcher does not auto-increment the version,
            # so the Ascend kernel keeps its own increment/autograd contract.
            return kernel.scatter_triton(self, dim, index, src)
        # Backend key: native ADInplaceOrView above owns version/autograd.
        with torch.no_grad():
            return kernel.scatter_triton(
                self, dim, index, src, _increment_version=False)

    def src_impl(self, dim, index, src):
        if counter is not None:
            counter["n"] = counter.get("n", 0) + 1
            counter["src"] = counter.get("src", 0) + 1
        return _invoke(self, dim, index, src)

    def value_impl(self, dim, index, value):
        if counter is not None:
            counter["n"] = counter.get("n", 0) + 1
            counter["value"] = counter.get("value", 0) + 1
        return _invoke(self, dim, index, value)

    lib = torch.library.Library("aten", "IMPL")
    for key in keys:
        lib.impl("scatter_.src", src_impl, key)
        lib.impl("scatter_.value", value_impl, key)
    return lib


register = register_a1
