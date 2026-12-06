#!/usr/bin/env python3
"""Render the drive2rag stacks and validate them with Docker Compose.

The script renders the CPU and nvidia-turing variants (nvidia-cuda on request)
into a working directory, applies the hard red line assertions and then runs a
real 'docker compose config --quiet' against every generated compose file.

Usage:
    python scripts/validate_compose.py
    python scripts/validate_compose.py --render-only --output DIR
    python scripts/validate_compose.py --profiles cpu,nvidia-turing

Exit codes: 0 all good, 1 a validation failed, 3 docker is not available.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPOSITORY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from drive2rag.config import ComputeProfile, default_config, write_env_file
from drive2rag.infra.templates import (
    RenderContext,
    assert_loopback_ports,
    assert_no_floating_tags,
    generate_env_values,
    render_ragflow_compose,
    render_nextcloud_compose,
    render_stack,
)

PROFILE_NAMES = ("cpu", "nvidia-turing", "nvidia-cuda")
DEFAULT_PROFILES = ("cpu", "nvidia-turing")

#: Rendered compose files are validated against a POSIX data directory so the
#: result is independent of the machine that runs the renderer.
VALIDATION_DATA_DIR = "/srv/drive2rag-data"

STACK_NAMES = ("nextcloud", "ragflow")


def render_profile(profile: ComputeProfile, workdir: Path) -> Path:
    """Render one profile into workdir and return the stack root."""
    config = default_config(profile)
    context = RenderContext.create(config, workdir, data_dir=VALIDATION_DATA_DIR)
    write_env_file(generate_env_values(), context.env_path)
    for rendered in render_stack(context):
        target = workdir / rendered.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered.content, encoding="utf-8")
        try:
            os.chmod(target, rendered.mode)
        except OSError:
            pass
    return workdir


def check_red_lines(context: RenderContext) -> None:
    """Assert the rendered stacks respect the security red lines."""
    for stack, document in (
        ("nextcloud", render_nextcloud_compose(context)),
        ("ragflow", render_ragflow_compose(context)),
    ):
        assert_no_floating_tags(document, source=stack + "/compose.yaml")
        assert_loopback_ports(document, source=stack + "/compose.yaml")


def compose_config_argv(compose_file: Path, env_file: Path) -> list[str]:
    """Build the docker compose argv used to validate one stack."""
    return [
        "docker",
        "compose",
        "--project-directory",
        str(compose_file.parent),
        "--env-file",
        str(env_file),
        "-f",
        str(compose_file),
        "config",
        "--quiet",
    ]


def validate_profile(profile: ComputeProfile, workdir: Path) -> list[str]:
    """Render, assert and validate one profile; return failure messages."""
    render_profile(profile, workdir)
    config = default_config(profile)
    context = RenderContext.create(config, workdir, data_dir=VALIDATION_DATA_DIR)
    check_red_lines(context)

    failures: list[str] = []
    for stack in STACK_NAMES:
        compose_file = workdir / stack / "compose.yaml"
        completed = subprocess.run(
            compose_config_argv(compose_file, workdir / ".env"),
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            failures.append(f"{profile.value}/{stack}: {detail}")
    return failures


def docker_available() -> bool:
    executable = shutil.which("docker")
    if executable is None:
        return False
    completed = subprocess.run(
        ["docker", "compose", "version"], capture_output=True, text=True
    )
    return completed.returncode == 0


def parse_profiles(raw: str) -> tuple[ComputeProfile, ...]:
    names = [item.strip() for item in raw.split(",") if item.strip()]
    if not names:
        raise ValueError("at least one profile is required")
    profiles = []
    for name in names:
        if name not in PROFILE_NAMES:
            allowed = ", ".join(PROFILE_NAMES)
            raise ValueError(f"unknown profile {name!r}, expected one of: {allowed}")
        profiles.append(ComputeProfile(name))
    return tuple(profiles)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles",
        default=",".join(DEFAULT_PROFILES),
        help="Comma separated compute profiles to validate.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Only render the files, do not call docker compose.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Directory to render into (default: a temporary directory).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    profiles = parse_profiles(args.profiles)

    temporary_root: Path | None = None
    if args.output:
        root = Path(args.output).resolve()
        root.mkdir(parents=True, exist_ok=True)
    else:
        temporary_root = Path(tempfile.mkdtemp(prefix="drive2rag-render-"))
        root = temporary_root

    failures: list[str] = []
    try:
        for profile in profiles:
            workdir = root / profile.value
            if workdir.exists():
                shutil.rmtree(workdir)
            workdir.mkdir(parents=True)
            try:
                profile_failures = validate_profile(profile, workdir)
            except Exception as error:  # noqa: BLE001 - report and continue
                failures.append(f"{profile.value}: {error}")
                continue
            if args.render_only:
                print(f"{profile.value}: rendered into {workdir}")
            elif profile_failures:
                failures.extend(profile_failures)
            else:
                print(f"{profile.value}: red lines ok, docker compose config ok")
    finally:
        if temporary_root is not None and not args.render_only:
            shutil.rmtree(temporary_root, ignore_errors=True)

    if args.render_only:
        return 0
    if not docker_available():
        print("validate_compose: docker compose is not available", file=sys.stderr)
        return 3
    if failures:
        for failure in failures:
            print(f"FAIL {failure}", file=sys.stderr)
        return 1
    print(f"validate_compose: {len(profiles)} profile(s) validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
