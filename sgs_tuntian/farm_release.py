"""生成并读取验收包的源码指纹，用于核对 EXE 与源码版本。"""

from hashlib import sha256
import json
from pathlib import Path


_ROOT = Path(__file__).resolve().parent
_MANIFEST = _ROOT / "assets" / "v2_build_manifest.json"
APP_VERSION = "2.5.0"


def build_record():
    if not _MANIFEST.is_file():
        return None
    return json.loads(_MANIFEST.read_text(encoding="utf-8"))


def snapshot_source():
    files = (*_ROOT.glob("*.py"), _ROOT / "tuntian.spec", _ROOT / "requirements.txt",
             _ROOT / "requirements-build.txt", *(_ROOT / "assets").rglob("*"))
    checksums = {}
    for path in sorted(files):
        if path.is_file() and path != _MANIFEST:
            checksums[path.relative_to(_ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    tree = sha256(json.dumps(checksums, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"version": APP_VERSION, "tree_sha256": tree, "files_sha256": checksums}


if __name__ == "__main__":
    record = snapshot_source()
    _MANIFEST.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(record["tree_sha256"])
