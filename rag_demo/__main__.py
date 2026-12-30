"""CLI entry point for building the NovaSeal SQLite index and serving the assistant."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .chat import Assistant
from .demo_model import DemoModel
from .model import PROFILES, Model, ModelError, OpenAIModel, OpenRouterZDRModel, SpendLedger
from .store import Store, build_database

DEFAULT_CONFIG = Path("data/novaseal/corpus_config.json")
DEFAULT_DB = Path("data/demo.sqlite")
DEFAULT_LEDGER = Path("data/spend/ledger.jsonl")
DEFAULT_PROFILE = "openrouter-gpt"
DEFAULT_PORT = 8768
DEFAULT_LIMIT = 0.15


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rag_demo",
        description="Build the NovaSeal FTS5 index or serve the technical document assistant.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build_cmd = sub.add_parser("build", help="Build the SQLite FTS5 database from corpus config.")
    build_cmd.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Path to corpus_config.json (default: {DEFAULT_CONFIG}).",
    )
    build_cmd.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help=f"Output SQLite database path (default: {DEFAULT_DB}).",
    )

    serve_cmd = sub.add_parser("serve", help="Start the localhost web server.")
    serve_cmd.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help=f"Path to SQLite database (default: {DEFAULT_DB}).",
    )
    serve_cmd.add_argument(
        "--mode",
        choices=("demo", "openrouter", "openai"),
        default="demo",
        help="Model backend mode (default: demo, no API key required).",
    )
    serve_cmd.add_argument(
        "--profile",
        choices=tuple(sorted(PROFILES)),
        default=DEFAULT_PROFILE,
        help=f"OpenRouter ZDR profile used when --mode=openrouter (default: {DEFAULT_PROFILE}).",
    )
    serve_cmd.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Localhost port on 127.0.0.1 (default: {DEFAULT_PORT}).",
    )
    serve_cmd.add_argument(
        "--ledger",
        type=Path,
        default=DEFAULT_LEDGER,
        help=f"JSONL spend ledger path for live models (default: {DEFAULT_LEDGER}).",
    )
    serve_cmd.add_argument(
        "--limit",
        type=float,
        default=DEFAULT_LIMIT,
        help=f"Maximum USD spend cap for live models (default: {DEFAULT_LIMIT:.2f}).",
    )
    return parser


def _make_model(args: argparse.Namespace) -> Model:
    if args.mode == "demo":
        return DemoModel()
    ledger = SpendLedger(args.ledger)
    if args.mode == "openrouter":
        return OpenRouterZDRModel.connect(args.profile, ledger, args.limit)
    if args.mode == "openai":
        return OpenAIModel(ledger=ledger, limit=args.limit)
    raise ValueError(f"Unsupported mode: {args.mode!r}")


def _cmd_build(args: argparse.Namespace) -> int:
    counts = build_database(args.config, args.db)
    print(
        f"Built {args.db} "
        f"({counts['documents']} documents, {counts['pages']} pages, {counts['records']} records; "
        f"general={counts['visible_general']}, engineering={counts['visible_engineering']})."
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .web import make_server

    store = Store(args.db)
    model = _make_model(args)
    assistant = Assistant(store, model)
    server = make_server(assistant, port=args.port)
    host, port = server.server_address[:2]
    print(f"Serving {store.label or args.db} with model '{model.name}' at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the requested subcommand."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            return _cmd_build(args)
        if args.command == "serve":
            return _cmd_serve(args)
    except (ModelError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
