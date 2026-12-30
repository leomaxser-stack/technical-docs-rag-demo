#!/usr/bin/env python3
"""Deterministic, zero-dependency privacy and secret hygiene scanner."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
    }
)

SKIP_REL_PATHS: frozenset[str] = frozenset(
    {
        "data/demo.sqlite",
        "data/demo.sqlite.tmp",
    }
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".pdf",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pyc",
        ".pyo",
        ".woff",
        ".woff2",
        ".zip",
        ".gz",
    }
)


@dataclass(frozen=True)
class Rule:
    """Single compiled privacy or secret detection rule."""

    name: str
    pattern: re.Pattern[str]
    redact_match: bool = False


@dataclass(frozen=True)
class Finding:
    """Single privacy or secret violation reported by the scanner."""

    location: str
    line: int
    rule: str
    excerpt: str


BUILTIN_RULES: tuple[Rule, ...] = (
    # Generic private filesystem paths (patterns avoid matching their own definitions).
    Rule("private_srv_path", re.compile(r"/(?:srv)/")),
    Rule("private_home_path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")),
    Rule("private_config_path", re.compile(r"\.config/[a-zA-Z0-9_-]+")),
    Rule("private_windows_user_path", re.compile(r"[A-Za-z]:\\Users\\")),
    # Generic API keys and bearer tokens.
    Rule("secret_openrouter_key", re.compile(r"sk-or-v1-[A-Za-z0-9]{16,}"), redact_match=True),
    Rule("secret_openai_key", re.compile(r"sk-[A-Za-z0-9_-]{20,}"), redact_match=True),
    Rule("secret_github_pat", re.compile(r"ghp_[A-Za-z0-9]{20,}"), redact_match=True),
    Rule("secret_aws_key", re.compile(r"AKIA[0-9A-Z]{16}"), redact_match=True),
    Rule("secret_bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9._-]{24,}"), redact_match=True),
    # Non-loopback private and Tailscale IPv4 literals (127.0.0.1 is explicitly allowed).
    Rule("private_ipv4_tailscale", re.compile(r"(?<!\d)100\.\d{1,3}\.\d{1,3}\.\d{1,3}(?!\d)")),
    Rule("private_ipv4_192_168", re.compile(r"(?<!\d)192\.168\.\d{1,3}\.\d{1,3}(?!\d)")),
    Rule("private_ipv4_10", re.compile(r"(?<!\d)10\.\d{1,3}\.\d{1,3}\.\d{1,3}(?!\d)")),
    Rule(
        "private_ipv4_172",
        re.compile(r"(?<!\d)172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}(?!\d)"),
    ),
)


def load_blocklist_rules(path: Path) -> list[Rule]:
    """Load case-insensitive literal blocklist phrases (one per line) from an external file."""
    if not path.is_file():
        raise FileNotFoundError(f"Blocklist file not found: {path}")
    rules: list[Rule] = []
    for idx, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        phrase = raw_line.strip()
        if not phrase or phrase.startswith("#"):
            continue
        rules.append(
            Rule(
                name=f"blocklist:{idx}",
                pattern=re.compile(re.escape(phrase), re.IGNORECASE),
                redact_match=True,
            )
        )
    return rules


def _should_skip_rel(rel_posix: str) -> bool:
    if rel_posix in SKIP_REL_PATHS or rel_posix.startswith("data/spend/"):
        return True
    parts = Path(rel_posix).parts
    return any(part in SKIP_DIRS for part in parts)


def collect_files(root: Path, *, exclude_path: Path | None = None) -> list[Path]:
    """Return sorted tracked and non-ignored workspace files under root."""
    resolved_root = root.resolve()
    excluded = exclude_path.resolve() if exclude_path is not None else None
    candidates: list[Path] = []

    if (resolved_root / ".git").exists():
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(resolved_root),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ],
            check=False,
            capture_output=True,
        )
        if proc.returncode == 0:
            raw_entries = proc.stdout.decode("utf-8", errors="replace").split("\x00")
            for rel in raw_entries:
                if not rel or _should_skip_rel(rel):
                    continue
                full = (resolved_root / rel).resolve()
                if excluded is not None and full == excluded:
                    continue
                if full.is_file():
                    candidates.append(full)
            return sorted(dict.fromkeys(candidates))

    for path in resolved_root.rglob("*"):
        if not path.is_file():
            continue
        rel_posix = path.relative_to(resolved_root).as_posix()
        if _should_skip_rel(rel_posix):
            continue
        full = path.resolve()
        if excluded is not None and full == excluded:
            continue
        candidates.append(full)
    return sorted(dict.fromkeys(candidates))


def _is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as handle:
            chunk = handle.read(8192)
    except OSError:
        return True
    return b"\x00" in chunk


def _format_excerpt(text: str, match: re.Match[str], *, redact: bool) -> str:
    if redact:
        token = match.group(0)
        prefix = token[:6] if len(token) > 10 else token[:2]
        return f"{prefix}...[redacted]"
    snippet = text.strip()
    if len(snippet) > 120:
        return snippet[:117] + "..."
    return snippet


def _scan_text_lines(
    location: str,
    lines: list[str],
    rules: tuple[Rule, ...],
) -> list[Finding]:
    findings: list[Finding] = []
    for line_no, line in enumerate(lines, start=1):
        for rule in rules:
            match = rule.pattern.search(line)
            if match is not None:
                findings.append(
                    Finding(
                        location=location,
                        line=line_no,
                        rule=rule.name,
                        excerpt=_format_excerpt(line, match, redact=rule.redact_match),
                    )
                )
    return findings


def collect_commits(root: Path) -> list[tuple[str, str]]:
    """Return (commit_sha, commit_message) pairs across all git refs under root."""
    resolved_root = root.resolve()
    if not (resolved_root / ".git").exists():
        return []
    proc = subprocess.run(
        ["git", "-C", str(resolved_root), "log", "--all", "--format=%H%x00%B%x00"],
        check=False,
        capture_output=True,
    )
    if proc.returncode != 0:
        return []
    tokens = proc.stdout.decode("utf-8", errors="replace").split("\x00")
    commits: list[tuple[str, str]] = []
    idx = 0
    while idx + 1 < len(tokens):
        sha = tokens[idx].strip()
        body = tokens[idx + 1]
        if sha:
            commits.append((sha, body))
        idx += 2
    return commits


def run_scan(
    root: Path,
    *,
    blocklist_file: Path | None = None,
) -> tuple[int, int, list[Finding]]:
    """Scan workspace filenames, text contents, and git commit messages."""
    rules: list[Rule] = list(BUILTIN_RULES)
    if blocklist_file is not None:
        rules.extend(load_blocklist_rules(blocklist_file))
    active_rules = tuple(rules)

    resolved_root = root.resolve()
    files = collect_files(resolved_root, exclude_path=blocklist_file)
    findings: list[Finding] = []

    for path in files:
        rel_posix = path.relative_to(resolved_root).as_posix()
        # Scan every file path and filename (including binary PNG/PDF filenames).
        for rule in active_rules:
            match = rule.pattern.search(rel_posix)
            if match is not None:
                findings.append(
                    Finding(
                        location=rel_posix,
                        line=0,
                        rule=f"path:{rule.name}",
                        excerpt=_format_excerpt(rel_posix, match, redact=rule.redact_match),
                    )
                )

        if _is_binary_file(path):
            continue

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        findings.extend(_scan_text_lines(rel_posix, content.splitlines(), active_rules))

    commits = collect_commits(resolved_root)
    for sha, message in commits:
        findings.extend(_scan_text_lines(f"commit:{sha[:10]}", message.splitlines(), active_rules))

    return len(files), len(commits), findings


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for automated privacy and secret scanning."""
    parser = argparse.ArgumentParser(
        description="Scan workspace files, filenames, and git commits for privacy or secret leaks."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help=f"Repository root directory to scan (default: {REPO_ROOT}).",
    )
    parser.add_argument(
        "--blocklist-file",
        type=Path,
        default=None,
        help="Optional external file containing one case-insensitive forbidden phrase per line.",
    )
    args = parser.parse_args(argv)

    try:
        file_count, commit_count, findings = run_scan(
            args.root,
            blocklist_file=args.blocklist_file,
        )
    except (FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for finding in findings:
        loc = f"{finding.location}:{finding.line}" if finding.line > 0 else finding.location
        print(f"{loc}: [{finding.rule}] {finding.excerpt}")

    noun = "finding" if len(findings) == 1 else "findings"
    print(f"Scanned {file_count} files, {commit_count} commits: {len(findings)} privacy {noun}")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
