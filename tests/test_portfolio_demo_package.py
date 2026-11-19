from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_portfolio_demo_package_is_safe_and_complete() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "verify_portfolio_demo_package.py"),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert '"case_count": 5' in result.stdout
    assert '"material_count": 5' in result.stdout
    assert '"runtime_file_count": 1' in result.stdout
    assert "verification passed" in result.stdout
