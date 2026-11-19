"""Fail closed when the portfolio demo whitelist is incomplete or unsafe."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = PROJECT_ROOT / "demo" / "portfolio-v1"
CASES_PATH = PACKAGE_ROOT / "cases.json"
MANIFEST_PATH = PACKAGE_ROOT / "manifest.json"

EXPECTED_CATEGORIES = {
    "normal",
    "amount_reduction",
    "missing_material",
    "duplicate_material",
    "policy_conflict",
}
ALLOWED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}
FORBIDDEN_PATH_PARTS = {
    ".env",
    ".git",
    ".runtime",
    ".tmp",
    "input",
    "output",
    "sealed",
}
TEXT_SECRET_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "mobile": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "windows_path": re.compile(r"[A-Za-z]:\\"),
    "api_key": re.compile(r"(?i)(api[_-]?key|secret|token)\s*[:=]"),
}


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_relative_material_path(value: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Material path escapes package: {value}")
    if any(part.lower() in FORBIDDEN_PATH_PARTS for part in relative.parts):
        raise ValueError(f"Material path contains forbidden directory: {value}")
    path = (PACKAGE_ROOT / relative).resolve()
    path.relative_to(PACKAGE_ROOT.resolve())
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(f"Material type is not allowed: {value}")
    if not path.is_file():
        raise FileNotFoundError(f"Whitelisted material is missing: {value}")
    return path


def check_relative_runtime_path(value: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Runtime path escapes package: {value}")
    if relative.parts[:1] != ("runtime",) or relative.suffix.lower() != ".json":
        raise ValueError(f"Runtime file is outside the reviewed directory: {value}")
    path = (PACKAGE_ROOT / relative).resolve()
    path.relative_to(PACKAGE_ROOT.resolve())
    if not path.is_file():
        raise FileNotFoundError(f"Whitelisted runtime file is missing: {value}")
    return path


def verify_text_privacy(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for label, pattern in TEXT_SECRET_PATTERNS.items():
        if pattern.search(text):
            raise ValueError(f"{path.name} contains forbidden {label}")


def verify() -> dict[str, int]:
    cases = load_json(CASES_PATH)
    manifest = load_json(MANIFEST_PATH)
    if cases.get("contains_real_personal_data") is not False:
        raise ValueError("Case catalog must declare no real personal data")
    if manifest.get("contains_real_personal_data") is not False:
        raise ValueError("Manifest must declare no real personal data")
    if cases.get("mode_label") != "演示模式":
        raise ValueError("Case catalog must use the 演示模式 label")

    case_items = cases.get("cases")
    if not isinstance(case_items, list) or len(case_items) != 5:
        raise ValueError("Exactly five demo cases are required")
    categories = {item.get("category") for item in case_items}
    if categories != EXPECTED_CATEGORIES:
        raise ValueError("Demo case categories are incomplete")
    if any(item.get("unsafe_auto_approval_allowed") is not False for item in case_items):
        raise ValueError("Every case must forbid unsafe automatic approval")

    referenced_paths: set[str] = set()
    for item in case_items:
        for value in item.get("materials", []):
            if not isinstance(value, str):
                raise ValueError("Material references must be strings")
            check_relative_material_path(value)
            referenced_paths.add(value)

    file_items = manifest.get("files")
    if not isinstance(file_items, list) or len(file_items) != 5:
        raise ValueError("Manifest must contain exactly five material files")
    manifest_paths: set[str] = set()
    for item in file_items:
        value = item.get("path")
        if not isinstance(value, str):
            raise ValueError("Manifest path must be a string")
        path = check_relative_material_path(value)
        content = path.read_bytes()
        if item.get("size_bytes") != len(content):
            raise ValueError(f"Size mismatch: {value}")
        if item.get("sha256") != sha256(content).hexdigest():
            raise ValueError(f"SHA-256 mismatch: {value}")
        if item.get("synthetic") is not True:
            raise ValueError(f"Material is not declared synthetic: {value}")
        if item.get("contains_real_personal_data") is not False:
            raise ValueError(f"Material privacy declaration failed: {value}")
        manifest_paths.add(value)

    if referenced_paths != manifest_paths:
        raise ValueError("Every manifest file must be referenced by a demo case")

    runtime_items = manifest.get("runtime_files")
    if not isinstance(runtime_items, list) or len(runtime_items) != 1:
        raise ValueError("Manifest must contain one reviewed runtime file")
    for item in runtime_items:
        value = item.get("path")
        if not isinstance(value, str):
            raise ValueError("Runtime manifest path must be a string")
        path = check_relative_runtime_path(value)
        content = path.read_bytes()
        if item.get("size_bytes") != len(content):
            raise ValueError(f"Runtime size mismatch: {value}")
        if item.get("sha256") != sha256(content).hexdigest():
            raise ValueError(f"Runtime SHA-256 mismatch: {value}")
        if item.get("reviewed_runtime_configuration") is not True:
            raise ValueError(f"Runtime file is not reviewed: {value}")
        if item.get("contains_real_personal_data") is not False:
            raise ValueError(f"Runtime privacy declaration failed: {value}")
        verify_text_privacy(path)
    verify_text_privacy(CASES_PATH)
    verify_text_privacy(PACKAGE_ROOT / "README.md")
    verify_text_privacy(MANIFEST_PATH)
    return {
        "case_count": len(case_items),
        "material_count": len(file_items),
        "referenced_material_count": len(referenced_paths),
        "runtime_file_count": len(runtime_items),
    }


def main() -> None:
    result = verify()
    print(json.dumps(result, ensure_ascii=False))
    print("Portfolio demo package verification passed")


if __name__ == "__main__":
    main()
