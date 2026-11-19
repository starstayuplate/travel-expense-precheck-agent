"""Show the PRECHECK RAG single-question and Agent whole-task boundary."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.precheck_rag_agent_demo import (
    render_precheck_rag_agent_demo,
    run_precheck_rag_agent_demo,
)


def _project_path(path: Path) -> Path:
    resolved = (
        path.resolve()
        if path.is_absolute()
        else (PROJECT_ROOT / path).resolve()
    )
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as error:
        raise ValueError("Precheck演示只允许读取项目目录内的夹具") from error
    return resolved


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path("data/precheck/PRECHECK-AGENT-01-development-case.json"),
        help="项目目录内的完全合成PRECHECK-AGENT-01夹具",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="演示输出格式",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8")
    args = _parse_args(argv)
    report = run_precheck_rag_agent_demo(_project_path(args.fixture))
    if args.format == "json":
        print(report.model_dump_json(indent=2))
    else:
        print(render_precheck_rag_agent_demo(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
