"""Merge supported operator implementations before FlagGems registration."""
from copy import deepcopy
from functools import wraps
from importlib import import_module, metadata, resources
import inspect
import json
import sys
import warnings

_STATE = {"attached": False, "profile": None, "reason": "FlagGems not imported",
          "versions": {}, "hardware": {}, "operators": {}, "registrations": 0,
          "native_preserved": {}, "autograd_companions": {}, "native_fallbacks": []}
_OWNERS = {}

# FlagGems registers the non-inplace aten::square at the device key only. ATen
# declares that operator CompositeImplicitAutograd, so the registered kernel
# takes the place of the decomposition that recorded the input gradient. On a
# PrivateUse1 stack the Autograd key then falls to the backend fallback and the
# gradient is lost (issues #86, #87). For the profiles listed, keep the
# FlagGems kernel in the forward and record the node here. Validated on Ascend
# 910C with FlagGems 5.3.5 and on 真武 810E with FlagGems 5.4.0+g0d95c2092
# (grad_fn _SquareBackward, gradient 2x/N bitwise). The in-place and out=
# overloads stay with FlagGems.
_AUTOGRAD_COMPANIONS = {"ascend910": ("square",), "thead-ppu-c2": ("square",)}

_SCALAR_TYPE_NAMES = {
    "bool": "Bool", "uint8": "Byte", "int8": "Char", "int16": "Short",
    "int32": "Int", "int64": "Long", "float16": "Half",
    "bfloat16": "BFloat16", "float32": "Float", "float64": "Double",
    "complex64": "ComplexFloat", "complex128": "ComplexDouble",
}


def _aten_dtype_name(dtype):
    return _SCALAR_TYPE_NAMES.get(str(dtype).rsplit(".", 1)[-1], str(dtype))


# FlagGems' index_add kernels lower to tl.atomic_add, which the PPU Triton
# backend does not support for int1: any bool index_add under a full enable
# fails with "atomic_add does not support int1" (issue #87). For the profiles
# listed, bool inputs are redirected to an int32-domain implementation with
# native OR-accumulation semantics (repeated indices OR together, alpha=-1
# keeps True; validated against native on device, 17-case battery ALL-PARITY).
# The int32 index_add_ dispatches to a supported kernel, so the recursion
# terminates after one level. dtype mismatches reproduce the native error
# message verbatim. Non-bool inputs take the upstream path unchanged.
_BOOL_INDEX_ADD_PROFILES = {"thead-ppu-c2": ("index_add", "index_add_")}

# FlagGems' aten::embedding_backward kernel silently returns uninitialized
# memory for the rows of every gathered index whenever it runs inside an
# autograd-engine backward on this stack (issue #87): the same call outside
# the engine and the native composite path are both exact, the garbage values
# change between runs, and only the scale_grad_by_freq-scaled rows are hit —
# i.e. the counts buffer of the engine-context execution is never zeroed.
# For the profiles listed, drop the host entry so the operator stays with the
# native decomposition (bitwise-exact against the no-enable reference in the
# official embedding consumer, only/all/context/spawn).
_NATIVE_FALLBACK_PROFILES = {"thead-ppu-c2": ("embedding_backward",)}


def _bool_index_add_guard(upstream, in_place):
    """Route bool index_add away from the unsupported int1 atomic."""
    @wraps(upstream)
    def index_add(inp, dim, index, src, alpha=1, *args, **kwargs):
        torch = sys.modules.get("torch")
        if torch is None or (inp.dtype != torch.bool and src.dtype != torch.bool):
            return upstream(inp, dim, index, src, alpha=alpha, *args, **kwargs)
        if inp.dtype != torch.bool or src.dtype != torch.bool:
            raise RuntimeError(
                "index_add_(): self (Bool) and source "
                f"({_aten_dtype_name(src.dtype)}) must have the same scalar type"
                if inp.dtype == torch.bool else
                f"index_add_(): self ({_aten_dtype_name(inp.dtype)}) and source "
                "(Bool) must have the same scalar type")
        if not in_place:
            inp = inp.clone()
        # Native bool index_add accumulates OR: the contribution of each source
        # element is (alpha * src) != 0. Read src before any write to out so a
        # src view of out stays identical to native; the out-of-place entry
        # works on a clone so its input is never modified.
        contrib = (src.to(torch.int32) * alpha) != 0
        acc = inp.to(torch.int32)
        acc.index_add_(dim, index, contrib.to(torch.int32))
        inp.copy_(acc != 0)
        return inp

    return index_add


def _square_companion(upstream):
    """``upstream`` forward with the input gradient of x * x, which is 2x."""
    node = []

    def gradient_node(torch):
        if not node:
            class Square(torch.autograd.Function):
                @staticmethod
                def forward(ctx, value):
                    ctx.save_for_backward(value)
                    return upstream(value)

                @staticmethod
                def backward(ctx, grad_output):
                    (value,) = ctx.saved_tensors
                    return grad_output * 2.0 * value

            node.append(Square)
        return node[0]

    @wraps(upstream)
    def square(value, *args, **kwargs):
        torch = sys.modules.get("torch")
        if (torch is None or not getattr(value, "requires_grad", False)
                or not torch.is_grad_enabled()):
            return upstream(value, *args, **kwargs)
        return gradient_node(torch).apply(value)

    square._flagos_registration = "paired"
    return square


def _keep_input_gradients(config, kwargs, replaced):
    """Per-profile host-entry adjustments; see the _*_PROFILES tables."""
    profile = _STATE.get("profile")
    schemas = _AUTOGRAD_COMPANIONS.get(profile, ())
    guard_schemas = _BOOL_INDEX_ADD_PROFILES.get(profile, ())
    fallback_schemas = _NATIVE_FALLBACK_PROFILES.get(profile, ())
    if not schemas and not guard_schemas and not fallback_schemas:
        return config
    include = kwargs.get("user_include_ops")
    excluded = kwargs.get("user_exclude_ops", kwargs.get("user_unused_ops_list", [])) or []
    cpp = kwargs.get("cpp_patched_ops", kwargs.get("cpp_patched_ops_list", [])) or []
    original_mapping = kwargs.get("full_config_by_func")
    kept = []
    for item in config:
        schema, host = item[0], item[1]
        if schema in fallback_schemas and getattr(host, "_flagos_record", None) is None:
            # Keep the native implementation for a host kernel that is broken
            # on this stack; the entry is dropped before registration.
            _STATE["native_fallbacks"].append(schema)
            continue
        if (schema not in schemas and schema not in guard_schemas
                or getattr(host, "attaches_autograd", False)
                or getattr(host, "_flagos_record", None) is not None or schema in cpp):
            kept.append(item)
            continue
        name = getattr(host, "__name__", schema)
        aliases = {schema, name}
        if original_mapping:
            aliases.update(alias for alias, items in original_mapping.items()
                           if any(other[0] == schema for other in items))
        if (include and aliases.isdisjoint(include)) or not aliases.isdisjoint(excluded):
            kept.append(item)
            continue
        if schema in schemas:
            companion = _square_companion(host)
            record = {"schema": schema, "profile": profile, "upstream": name,
                      "state": "pending", "registered_keys": [], "reason": None}
            companion._flagos_record = record
            wrapped = (schema, companion) + tuple(item[2:])
            replaced[id(item)] = wrapped
            _STATE["autograd_companions"][schema] = record
            _OWNERS.setdefault(id(kwargs.get("lib")), []).append(record)
            kept.append(wrapped)
            continue
        guard = _bool_index_add_guard(host, in_place=schema.endswith("_"))
        wrapped = (schema, guard) + tuple(item[2:])
        replaced[id(item)] = wrapped
        kept.append(wrapped)
    return kept


class _DispatchLibrary:
    """Keep the registrar's Library lifetime and apply per-schema dispatch keys."""
    def __init__(self, lib):
        self._lib = lib
        self._installed = set()

    def __getattr__(self, key):
        return getattr(self._lib, key)

    def impl(self, op, fn, dispatch_key="", *args, **kwargs):
        policy = getattr(fn, "_flagos_registration", "device")
        if policy == "device" or dispatch_key.startswith("Autograd"):
            keys = (dispatch_key,)
        else:
            if dispatch_key not in ("CPU", "CUDA", "PrivateUse1"):
                raise ValueError(f"Unsupported device dispatch key: {dispatch_key}")
            autograd = "Autograd" + dispatch_key
            keys = (autograd, dispatch_key) if policy == "paired" else (autograd,)
        record = getattr(fn, "_flagos_record", None)
        for key in keys:
            if record is not None and (op, key) in self._installed:
                continue
            try:
                self._lib.impl(op, fn, key, *args, **kwargs)
            except Exception as exc:
                if record is not None:
                    record.update(state="registration_failed", reason=f"{key}: {exc}")
                raise
            if record is not None:
                self._installed.add((op, key))
                record["registered_keys"].append(key)
                record.update(state="offered", reason=None)


def status():
    return deepcopy(_STATE)


def _version(distribution, module):
    versions = []
    value = getattr(module, "__version__", None)
    if value is not None:
        versions.append(str(value))
    try:
        versions.append(metadata.version(distribution))
    except metadata.PackageNotFoundError:
        pass
    return list(dict.fromkeys(versions))


def _manifest():
    return json.loads(resources.files("flagos_op").joinpath("manifest.json").read_text())


def _profile(gems, manifest):
    torch = sys.modules.get("torch")
    versions = {"flag_gems": _version("flag-gems", gems),
                "torch": _version("torch", torch)}
    _STATE["versions"] = versions
    device = getattr(getattr(gems, "runtime", None), "device", None)
    if device is None:
        device = getattr(sys.modules.get("flag_gems.runtime"), "device", None)
    vendor_name = str(getattr(device, "vendor_name", ""))
    device_name = str(getattr(device, "name", ""))
    vendor, name = vendor_name.casefold(), device_name.casefold()
    from .hardware import detect
    hardware = detect(torch, vendor_name, device_name)
    _STATE["hardware"] = hardware
    matches = []
    for p in manifest.get("profiles", []):
        if not isinstance(p, dict):
            continue
        if not all(p.get(k) and p[k] in v for k, v in versions.items()):
            continue
        if vendor not in [str(x).casefold() for x in p.get("vendor_names", [])]:
            continue
        names = p.get("device_names", [])
        if names and name not in [str(x).casefold() for x in names]:
            continue
        models = p.get("model_names", [])
        if models:
            model = hardware["model_name"]
            if model is None or not any(str(x).casefold() in model.casefold() for x in models):
                continue
        matches.append(p)
    if len(matches) != 1:
        _STATE["reason"] = "No unique exact-version, vendor and device profile matched"
        return None
    _STATE["profile"] = matches[0]["name"]
    _STATE["reason"] = None
    return matches[0]


def _merge(config, kwargs, entries, version):
    config = list(config)
    _STATE["native_preserved"] = {}
    _STATE["autograd_companions"] = {}
    _STATE["native_fallbacks"] = []
    original_mapping = kwargs.get("full_config_by_func")
    replaced = {}
    candidate_items = []
    by_schema = {item[0]: i for i, item in enumerate(config)}
    schemas = [entry.get("schema", entry["operator"]) for entry in entries]
    if len(schemas) != len(set(schemas)):
        raise ValueError("Duplicate candidate schema in the selected profile")
    for entry in entries:
        schema = entry.get("schema", entry["operator"])
        old = config[by_schema[schema]] if schema in by_schema else None
        name = old[1].__name__ if old else entry.get("function_name", entry["operator"])
        include = kwargs.get("user_include_ops")
        excluded = kwargs.get("user_exclude_ops", kwargs.get("user_unused_ops_list", [])) or []
        aliases = {name, schema, entry["operator"], entry.get("function_name", name)}
        if original_mapping:
            aliases.update(alias for alias, items in original_mapping.items()
                           if any(item[0] == schema for item in items))
        if (include and aliases.isdisjoint(include)) or not aliases.isdisjoint(excluded):
            continue
        cpp = kwargs.get("cpp_patched_ops", kwargs.get("cpp_patched_ops_list", [])) or []
        if schema in cpp:
            continue
        record = {"schema": schema, "profile": entry["profile"], "state": "pending",
                  "registered_keys": [],
                  "hits": 0, "failures": 0, "fallbacks": 0, "reason": None}
        _STATE["operators"][schema] = record
        try:
            module, attr = entry["adapter"].split(":", 1)
            implementation = getattr(import_module(module), attr)(entry)
            if not callable(implementation):
                raise TypeError("adapter factory must return a callable")
        except Exception as exc:
            record.update(state="unavailable", reason=f"{type(exc).__name__}: {exc}")
            warnings.warn(f"FlagOS-OP {schema} unavailable; retaining FlagGems entry: {exc}", RuntimeWarning)
            continue
        def make_counted(fn, rec, fn_name):
            @wraps(fn)
            def counted(*args, **kw):
                try:
                    if rec["schema"] == "_sparse_mm":
                        torch = sys.modules["torch"]
                        matrix = args[0] if args else kw["self"]
                        if matrix.layout != torch.sparse_csr:
                            keys = torch._C.DispatchKeySet(torch._C.DispatchKey.CompositeImplicitAutograd)
                            output = torch.ops.aten._sparse_mm.default.redispatch(keys, *args, **kw)
                            rec["fallbacks"] += 1
                            rec["reason"] = "Non-CSR input kept native"
                            return output
                    result = fn(*args, **kw)
                except Exception as exc:
                    rec["failures"] += 1
                    rec["reason"] = f"{type(exc).__name__}: {exc}"
                    rec["state"] = "execution_failed"
                    raise
                rec["hits"] += 1
                rec["state"] = "consumed"
                return result
            counted.__name__ = fn_name
            return counted
        fn = make_counted(implementation, record, name)
        fn._flagos_registration = entry.get("registration", "device")
        fn._flagos_record = record
        # Preserve host conditions, overload names, and supported extra keys.
        def replacement(source):
            item = (schema, fn) + (tuple(source[2:]) if source else ())
            if extra:
                condition = item[2] if len(item) > 2 else lambda: True
                existing = item[3] if len(item) > 3 else ()
                item = (schema, fn, condition, tuple(dict.fromkeys([*existing, *extra])))
            return item
        extra = entry.get("extra_dispatch_keys", [])
        if extra and not version.startswith("5.4."):
            record.update(state="unavailable", reason="Extra dispatch keys require FlagGems 5.4 registrar")
            continue
        if old:
            # Conditional alternatives may deliberately share a schema. Keep
            # their conditions/extra keys and replace each corresponding tuple.
            for index, source in enumerate(config):
                if source[0] == schema:
                    config[index] = replacement(source)
                    replaced[id(source)] = config[index]
                    candidate_items.append((config[index], entry))
        else:
            by_schema[schema] = len(config)
            item = replacement(None)
            config.append(item)
            candidate_items.append((item, entry))
        record["state"] = "offered"
        _OWNERS.setdefault(id(kwargs.get("lib")), []).append(record)
    config = _keep_input_gradients(config, kwargs, replaced)
    # P800 wrappers delegate to these vendor kernels. Registering FlagGems at
    # the same base overload would change that delegation even though our
    # candidate itself uses a distinct overload or the Autograd key.
    delegates = {
        "gelu": ("gelu_backward",),
        "layer_norm": ("native_layer_norm", "native_layer_norm_backward"),
        "native_layer_norm": ("native_layer_norm", "native_layer_norm_backward"),
        "softmax": ("_softmax", "_softmax_backward_data"),
        "_softmax": ("_softmax", "_softmax_backward_data"),
    }
    preserve = {}
    if version.startswith("5.0."):
        for _, entry in candidate_items:
            if (entry.get("profile") == "p800-kunlunxin-gems5"
                    and entry.get("backend") == "p800_kunlunxin"):
                for schema in delegates.get(entry["operator"], ()):
                    preserve.setdefault(schema, set()).add(entry.get("schema", entry["operator"]))
    removed = {id(item) for item in config if item[0] in preserve}
    config = [item for item in config if id(item) not in removed]
    _STATE["native_preserved"] = {
        schema: {"reason": "P800 candidate delegates to the vendor base kernel",
                 "candidates": sorted(owners)}
        for schema, owners in preserve.items()
    }
    # The P800 CSR SpMM backward hands a CSR gradient back to the ``values`` leaf,
    # which needs the constructor's autograd on that stack (issue #88). Ask for the
    # companion while the entry is being registered: parent, context and spawned
    # processes all register the entry through this function.
    if any(entry.get("operator") == "spmm" and str(entry.get("profile", "")).startswith("p800-")
           for _, entry in candidate_items):
        from .p800_csr_autograd import ensure_installed
        try:
            _STATE["sparse_autograd_compat"] = ensure_installed()
        except Exception as exc:  # noqa: BLE001 - the entry itself stays registered
            _STATE["sparse_autograd_compat"] = {
                "state": "failed", "reason": f"{type(exc).__name__}: {exc}", "installed": False}
    # The P800 linear entry is invisible to natural model code: torch_xmlir replaces
    # F.linear/nn.Linear at the Python layer with a hydrax path that never dispatches
    # aten::linear (issue #88, known-issues #27). Route the natural chain back to the
    # native entry and provide the composite backward while the entry is registered:
    # parent, context and spawned processes all register the entry through this function.
    if any(entry.get("operator") == "linear" and str(entry.get("profile", "")).startswith("p800-")
           for _, entry in candidate_items):
        from .p800_linear_route import ensure_installed
        try:
            _STATE["linear_route_compat"] = ensure_installed()
        except Exception as exc:  # noqa: BLE001 - the entry itself stays registered
            _STATE["linear_route_compat"] = {
                "state": "failed", "reason": f"{type(exc).__name__}: {exc}", "installed": False}
    if "full_config_by_func" in kwargs:
        # Preserve upstream friendly aliases (e.g. softmax -> softmax_out),
        # their ordering, and aliases to non-candidate operators.
        mapping = {alias: [replaced.get(id(item), item) for item in items
                          if id(replaced.get(id(item), item)) not in removed]
                   for alias, items in (original_mapping or {}).items()}
        for item in config:
            alias = item[1].__name__
            if alias not in mapping:
                mapping[alias] = [candidate for candidate in config
                                  if candidate[1].__name__ == alias]
        for item, entry in candidate_items:
            for alias in {item[1].__name__, item[0], entry["operator"], entry.get("function_name", item[0])}:
                bucket = mapping.setdefault(alias, [])
                if not any(candidate is item for candidate in bucket):
                    bucket.append(item)
        # Upstream iterates every requested alias independently. Ensure our
        # additional aliases cannot cause the same tuple to register twice.
        seen = set()
        includes = list(dict.fromkeys(kwargs.get("user_include_ops") or []))
        if "user_include_ops" in kwargs:
            kwargs["user_include_ops"] = includes
        for alias in includes:
            unique = []
            for item in mapping.get(alias, []):
                if id(item) not in seen:
                    unique.append(item)
                    seen.add(id(item))
            if alias in mapping:
                mapping[alias] = unique
        kwargs["full_config_by_func"] = mapping
    return config, kwargs


def _legacy_selection(registrar, include):
    if not isinstance(include, (list, tuple, set)) or not all(isinstance(s, str) for s in include):
        raise TypeError("FlagGems 4.2 compatibility requires an explicit list of operator names")

    @wraps(registrar)
    def selected(*args, **kwargs):
        return registrar(*args, **kwargs)

    selected._flagos_only = frozenset(include)
    return selected


def _legacy_api(gems, context):
    """Support explicit include lists when the host only exposes enable(unused)."""
    if hasattr(gems, "only_enable") or not hasattr(gems, "enable"):
        return
    signature = inspect.signature(gems.enable)
    default_registrar = signature.parameters["registrar"].default
    default_lib = signature.parameters["lib"].default

    def only_enable(lib=default_lib, include=None, registrar=default_registrar, **options):
        if not include:
            warnings.warn("No explicit include entries provided for FlagGems 4.2", RuntimeWarning)
            return
        return gems.enable(lib=lib, registrar=_legacy_selection(registrar, include), **options)

    gems.only_enable = only_enable
    if isinstance(context, type) and "include" not in inspect.signature(context).parameters:
        initialize = context.__init__

        def init(self, *args, include=None, **kwargs):
            initialize(self, *args, **kwargs)
            if include:
                self.registrar = _legacy_selection(self.registrar, include)

        context.__init__ = init


def attach(gems):
    """Wrap public registration calls while keeping their original lifecycle."""
    if getattr(gems, "_flagos_op_attached", False):
        return
    try:
        manifest = _manifest()
        profile = _profile(gems, manifest)
        if profile is None:
            return
        entries = [e for e in manifest.get("entries", [])
                   if e.get("profile") == profile["name"] and e.get("enabled", True)]
        replacements = {}
        for name in ("enable", "only_enable"):
            original = getattr(gems, name, None)
            if original is None:
                continue
            signature = inspect.signature(original)
            if "registrar" not in signature.parameters:
                raise TypeError(f"Unsupported {name} signature without registrar")
            def make_wrapper(original, signature):
                @wraps(original)
                def wrapped(*args, **kwargs):
                    bound = signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                    registrar = bound.arguments["registrar"]
                    @wraps(registrar)
                    def merged(config, *reg_args, **reg_kwargs):
                        # Known FlagGems versions pass all registrar options by keyword.
                        if reg_args:
                            raise TypeError("Unsupported positional registrar options")
                        selected = getattr(registrar, "_flagos_only", None)
                        if selected is not None:
                            reg_kwargs["user_include_ops"] = selected
                        config, reg_kwargs = _merge(config, reg_kwargs, entries, profile["flag_gems"])
                        if selected is not None:
                            reg_kwargs.pop("user_include_ops")
                            aliases = {e["schema"] for e in entries if e["operator"] in selected
                                       or e.get("function_name") in selected}
                            config = [item for item in config if item[0] in selected
                                      or item[0] in aliases or item[1].__name__ in selected]
                        library = reg_kwargs.get("lib")
                        if hasattr(library, "impl") and any(
                            hasattr(item[1], "_flagos_record") for item in config
                        ):
                            reg_kwargs["lib"] = _DispatchLibrary(library)
                        try:
                            result = registrar(config, **reg_kwargs)
                        except Exception as exc:
                            for rec in _OWNERS.get(id(library), []):
                                rec.update(state="registration_failed", reason=f"{type(exc).__name__}: {exc}")
                            raise
                        _STATE["registrations"] += 1
                        return result
                    bound.arguments["registrar"] = merged
                    return original(*bound.args, **bound.kwargs)
                return wrapped
            replacements[name] = make_wrapper(original, signature)
        for name, fn in replacements.items():
            setattr(gems, name, fn)
        context = getattr(gems, "use_gems", None)
        if profile["flag_gems"].startswith("4.2."):
            _legacy_api(gems, context)
        if isinstance(context, type) and hasattr(context, "__exit__"):
            original_exit = context.__exit__
            @wraps(original_exit)
            def context_exit(self, *args):
                owner = id(getattr(self, "lib", None))
                result = original_exit(self, *args)
                for rec in _OWNERS.pop(owner, []):
                    rec["state"] = "context_exited"
                return result
            context.__exit__ = context_exit
        gems._flagos_op_attached = True
        _STATE["attached"] = True
    except Exception as exc:
        _STATE["reason"] = f"Integration unavailable: {type(exc).__name__}: {exc}"
        warnings.warn(_STATE["reason"], RuntimeWarning)
