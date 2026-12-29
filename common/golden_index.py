"""Check a generated golden index before selecting an accelerator backend."""

import json
from collections import Counter


def load_golden_index(directory, spec_path, shape_field):
    import yaml

    index = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    entries = index.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Golden index must contain at least one case")

    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if index.get("op") != spec["op"] or index.get("device") != "cpu":
        raise ValueError("Golden index must match the operator and CPU reference")

    filenames = [entry["file"] for entry in entries]
    if len(set(filenames)) != len(filenames):
        raise ValueError("Golden index contains duplicate case files")

    basic = spec["cases"]["basic"]
    expected = Counter(
        (dtype, tuple(shape))
        for dtype in basic["dtypes"]
        for shape in basic[shape_field]
        for _ in range(basic["seeds_per_case"])
    )
    actual = Counter((entry["dtype"], tuple(entry["shape"])) for entry in entries)
    if actual != expected or any(entry["case"] != "basic" for entry in entries):
        raise ValueError("Golden index does not match the expected cases")
    return entries
