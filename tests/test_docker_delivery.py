from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_has_reproducible_non_root_runtime() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "FROM python:3.11-slim" in dockerfile
    assert "ENV PYTHONDONTWRITEBYTECODE=1" in dockerfile
    assert "ENV PYTHONUNBUFFERED=1" in dockerfile
    assert "WORKDIR /app" in dockerfile
    assert "pip install --no-cache-dir -r requirements.txt" in dockerfile
    assert "COPY requirements.txt" in dockerfile
    assert "RUN useradd" in dockerfile
    assert "COPY app" in dockerfile
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert '"0.0.0.0"' in dockerfile
    assert '"8001"' in dockerfile


def test_dockerignore_excludes_local_and_secret_files() -> None:
    ignored = {
        line.strip()
        for line in (PROJECT_ROOT / ".dockerignore")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.startswith("#")
    }

    required = {
        ".env",
        ".venv",
        ".git",
        "__pycache__",
        "**/__pycache__",
        "**/*.pyc",
        ".pytest_cache",
        "tests",
        "learning",
        "docs",
    }
    assert required <= ignored
