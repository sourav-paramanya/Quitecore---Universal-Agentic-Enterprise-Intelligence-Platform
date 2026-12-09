"""Command line: `python -m evals validate | materialize | run`."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from app.core.config import get_settings
from app.knowledge.structured_kb import REPO_ROOT, load_knowledge_base
from evals.dataset import GOLDEN_FILE, DatasetError, load_dataset
from evals.materialize import materialize_golden, write_golden
from evals.report import render_markdown, summarize
from evals.runner import PIPELINES, run_eval
from evals.validate import coverage, validate_dataset

DEFAULT_DATASET = REPO_ROOT / "evals" / "datasets" / "v1"
DEFAULT_RAG_DIR = REPO_ROOT / "data" / "docs"
DEFAULT_OUT = REPO_ROOT / "evals" / "reports"


def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def _validate(args: argparse.Namespace) -> int:
    ds = load_dataset(args.dataset)
    issues = validate_dataset(ds, load_knowledge_base(), args.rag_dir)
    for i in issues:
        print(f"{i.severity} {i.code} {i.case_id or '-'}: {i.message}")
    cov = coverage(ds)
    print("\nCoverage")
    for group, counts in cov.items():
        print(f"  {group}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    errors = sum(i.severity == "error" for i in issues)
    print(f"\n{errors} errors, {len(issues) - errors} warnings, {len(ds.cases)} cases")
    return 1 if errors else 0


def _materialize(args: argparse.Namespace) -> int:
    settings = get_settings()
    if not settings.sql_database_uri:
        print("SQL_DATABASE_URI is not set")
        return 2
    from app.sql.executor import make_readonly_engine

    ds = load_dataset(args.dataset)
    engine = make_readonly_engine(settings.sql_database_uri)
    try:
        golden, errors = materialize_golden(
            ds, engine, timeout_s=settings.sql_query_timeout_sec, only_stale=not args.all
        )
    finally:
        engine.dispose()
    write_golden(args.dataset / GOLDEN_FILE, golden)
    for e in errors:
        print(f"error {e}")
    print(f"{len(golden)} golden entries written, {len(errors)} errors")
    return 1 if errors else 0


def _run(args: argparse.Namespace) -> int:
    if args.pipeline not in PIPELINES:
        print(f"unknown pipeline {args.pipeline!r}; available: {', '.join(sorted(PIPELINES))}")
        return 2
    ds = load_dataset(args.dataset)
    report = run_eval(ds, PIPELINES[args.pipeline](ds), case_ids=set(args.case) if args.case else None)
    summary = summarize(report)
    md = render_markdown(report, summary)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d-%H%M%S}-{args.pipeline}"
    payload = {"report": report.model_dump(mode="json"), "summary": summary.model_dump(mode="json")}
    (args.out / f"{stem}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _understand(args: argparse.Namespace) -> int:
    from evals.understand import evaluate_understanding, render_understanding_report

    report = evaluate_understanding(load_dataset(args.dataset), load_knowledge_base())
    md = render_understanding_report(report)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d-%H%M%S}-understanding"
    (args.out / f"{stem}.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (args.out / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m evals")
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("validate", help="check the dataset against the knowledge DB")
    v.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    v.add_argument("--rag-dir", type=Path, default=DEFAULT_RAG_DIR)
    v.set_defaults(func=_validate)

    m = sub.add_parser("materialize", help="compute golden numbers from the read-only DB")
    m.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    m.add_argument("--all", action="store_true", help="recompute fresh entries too")
    m.set_defaults(func=_materialize)

    r = sub.add_parser("run", help="score a pipeline on the dataset")
    r.add_argument("--pipeline", required=True)
    r.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    r.add_argument("--out", type=Path, default=DEFAULT_OUT)
    r.add_argument("--case", action="append", help="only this case id (repeatable)")
    r.set_defaults(func=_run)

    u = sub.add_parser("understand", help="offline understanding eval (no LLM)")
    u.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    u.add_argument("--out", type=Path, default=DEFAULT_OUT)
    u.set_defaults(func=_understand)
    return p


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    args = _parser().parse_args(argv)
    try:
        return args.func(args)
    except DatasetError as err:
        print(f"dataset error: {err}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
