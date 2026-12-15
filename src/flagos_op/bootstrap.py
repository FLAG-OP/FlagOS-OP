"""Import hook installed by the wheel's .pth file, without importing torch."""
import os
import sys


class _Loader:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        # Resources and inspect.get_source still use the actual package loader.
        return getattr(self.original, name)

    def create_module(self, spec):
        create = getattr(self.original, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module):
        self.original.exec_module(module)
        from .runtime import attach
        attach(module)


class _Finder:
    _flagos_op_hook = True

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "flag_gems":
            return None
        # Delegate to the existing finder chain without recursive find_spec.
        for finder in tuple(sys.meta_path):
            if finder is self or getattr(finder, "_flagos_op_hook", False):
                continue
            find = getattr(finder, "find_spec", None)
            if find is None:
                continue
            spec = find(fullname, path, target)
            if spec is not None:
                if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _Loader(spec.loader)
                return spec
        return None


def install():
    """Idempotently prepare integration for future FlagGems imports."""
    if os.environ.get("FLAGOS_OP_DISABLE") == "1":
        return
    if not any(getattr(f, "_flagos_op_hook", False) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    module = sys.modules.get("flag_gems")
    if module is not None and not getattr(getattr(module, "__spec__", None), "_initializing", False):
        from .runtime import attach
        attach(module)
