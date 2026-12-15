"""Select only operator runtime files, keeping source checkout names private."""
import sys
import tempfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_manifest import candidate_manifest, manifest_json


class RuntimeFiles(BuildHookInterface):
    def initialize(self, version, build_data):
        root = Path(self.root)
        data = candidate_manifest(root)
        if self.metadata.version != data["version"]:
            raise ValueError("Wheel and candidate versions disagree")
        self._stage = tempfile.TemporaryDirectory(prefix="flagos-wheel-")
        path = Path(self._stage.name) / "manifest.json"
        path.write_text(manifest_json(data), encoding="utf-8")
        files = build_data["force_include"]
        files[str(path)] = "flagos_op/manifest.json"
        files[str(root / "packaging/flagos_op.pth")] = "flagos_op.pth"
        for source in data["sources"]:
            files[str(root / source)] = "flagos_op/" + source

    def finalize(self, version, build_data, artifact_path):
        self._stage.cleanup()
