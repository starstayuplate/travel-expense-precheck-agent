"""Build the deployment-whitelisted synthetic portfolio demo package."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil

from generate_precheck_test_materials import generate_materials


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = PROJECT_ROOT / "demo" / "portfolio-v1"
MATERIAL_ROOT = PACKAGE_ROOT / "materials"
RUNTIME_ROOT = PACKAGE_ROOT / "runtime"
CASES_PATH = PACKAGE_ROOT / "cases.json"
MANIFEST_PATH = PACKAGE_ROOT / "manifest.json"
SOURCE_RULE_CATALOG = (
    PROJECT_ROOT / "data" / "precheck" / "source-backed-rule-catalog-v1.json"
)

MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def file_record(path: Path) -> dict[str, object]:
    relative = path.relative_to(PACKAGE_ROOT).as_posix()
    content = path.read_bytes()
    return {
        "path": relative,
        "size_bytes": len(content),
        "sha256": sha256(content).hexdigest(),
        "media_type": MEDIA_TYPES[path.suffix.lower()],
        "synthetic": True,
        "contains_real_personal_data": False,
    }


def runtime_file_record(path: Path) -> dict[str, object]:
    relative = path.relative_to(PACKAGE_ROOT).as_posix()
    content = path.read_bytes()
    return {
        "path": relative,
        "size_bytes": len(content),
        "sha256": sha256(content).hexdigest(),
        "media_type": "application/json",
        "reviewed_runtime_configuration": True,
        "contains_real_personal_data": False,
    }


def main() -> None:
    if not CASES_PATH.is_file():
        raise FileNotFoundError(f"Missing case catalog: {CASES_PATH}")

    generated = generate_materials(MATERIAL_ROOT)
    material_paths = sorted(
        path for path in generated if path.suffix.lower() in MEDIA_TYPES
    )
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    runtime_catalog = RUNTIME_ROOT / SOURCE_RULE_CATALOG.name
    shutil.copy2(SOURCE_RULE_CATALOG, runtime_catalog)
    manifest = {
        "schema_version": "portfolio-demo-manifest-1",
        "package_version": "portfolio-v1",
        "mode_label": "演示模式",
        "contains_real_personal_data": False,
        "material_count": len(material_paths),
        "files": [file_record(path) for path in material_paths],
        "runtime_files": [runtime_file_record(runtime_catalog)],
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Built {len(material_paths)} synthetic materials")
    print(MANIFEST_PATH)


if __name__ == "__main__":
    main()
