#!/usr/bin/env python3
"""Secret and personal-data scan gate for the drive2rag repository.

Run it before every push::

    python scripts/secret_scan.py .

Exit code 0 means the tree is clean, 1 means at least one finding, 2 means the
path could not be scanned. Findings are reported as path:line: rule and never
include the matched text, so a real leak is not amplified into a terminal, a
log file or a CI transcript.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Finding", "main", "scan_text"]

SKIP_DIRECTORIES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
        "dist",
        "node_modules",
        ".agy-dsh-loop",
    }
)

SKIP_SUFFIXES = frozenset(
    {
        ".pyc",
        ".pyo",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".woff",
        ".woff2",
        ".ttf",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".bin",
        ".mo",
    }
)

# Assembled from fragments on purpose: this file has to pass its own scan.
BANNED_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    ("personal-tailnet", "tail" + "391654"),
    ("private-address-prefix", "100." + "98."),
    ("personal-account", "cheny" + "oo"),
    ("personal-dns-suffix", "ts." + "net"),
)

BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ragflow-api-key", re.compile(r"\bragflow-[0-9A-Za-z]{32}\b")),
    (
        "github-token",
        re.compile(
            r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"
        ),
    ),
    ("provider-api-key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("private-key-block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)


@dataclass(frozen=True)
class Finding:
    """One rule violation, located but never quoted."""

    path: str
    line: int
    rule: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}"


def _iter_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRECTORIES for part in path.relative_to(root).parts[:-1]):
            continue
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        yield path


def scan_text(relative_path: str, text: str) -> list[Finding]:
    """Return every rule violation found in text."""
    findings: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        lowered = line.lower()
        for rule, needle in BANNED_SUBSTRINGS:
            if needle in lowered:
                findings.append(Finding(relative_path, number, rule))
        for rule, pattern in BANNED_PATTERNS:
            if pattern.search(line):
                findings.append(Finding(relative_path, number, rule))
    return findings


def scan_file(path: Path, root: Path) -> list[Finding]:
    try:
        data = path.read_bytes()
    except OSError:
        return []
    if b"\x00" in data:
        return []
    return scan_text(str(path.relative_to(root)), data.decode("utf-8", "replace"))


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan a tree for secrets and personal data."
    )
    parser.add_argument("root", nargs="?", default=".", help="Repository root to scan.")
    parser.add_argument(
        "--quiet", action="store_true", help="Only print the final verdict."
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = Path(args.root)
    if not root.is_dir():
        print(f"secret_scan: not a directory: {root}", file=sys.stderr)
        return 2
    root = root.resolve()

    findings: list[Finding] = []
    scanned = 0
    for path in _iter_files(root):
        scanned += 1
        findings.extend(scan_file(path, root))

    if not args.quiet:
        for finding in findings:
            print(finding)

    if findings:
        print(f"secret_scan: FAIL - {len(findings)} finding(s) in {scanned} file(s)")
        return 1
    print(f"secret_scan: clean - {scanned} file(s) scanned, 0 findings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
