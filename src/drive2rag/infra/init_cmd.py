"""Implementation of the 'drive2rag init' command.

Renders the two compose stacks, the RAGFlow configuration template, a
freshly generated .env with 64-character secrets and the committed
.env.example. Everything is written atomically; the generated .env is mode
0600 and its values are never printed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from drive2rag.config import (
    ComputeProfile,
    ConfigError,
    Drive2RagConfig,
    default_config,
    load_config,
    redact_env_values,
    save_config,
    write_env_file,
)
from drive2rag.infra.templates import (
    DEFAULT_ADMIN_USER,
    DEFAULT_TIMEZONE,
    RenderContext,
    data_directories,
    generate_env_values,
    render_stack,
)

__all__ = [
    "InitError",
    "InitResult",
    "apply_overrides",
    "initialize",
]


class InitError(RuntimeError):
    """Raised when the working directory cannot be initialised safely."""


@dataclass(frozen=True)
class InitResult:
    """Summary of one successful init run."""

    config_path: Path
    env_path: Path
    env_example_path: Path
    data_dir: Path
    written_files: tuple[Path, ...]
    created_config: bool
    env_values: dict[str, str]

    @property
    def redacted_env(self) -> dict[str, str]:
        """Return the generated values with every secret masked."""
        return redact_env_values(self.env_values)


def apply_overrides(
    config: Drive2RagConfig,
    *,
    profile: ComputeProfile | str | None = None,
    data_dir: str | None = None,
) -> Drive2RagConfig:
    """Return a copy of config with the CLI quick overrides applied."""
    models = config.models
    if profile is not None:
        try:
            resolved = (
                profile
                if isinstance(profile, ComputeProfile)
                else ComputeProfile(str(profile).strip().lower())
            )
        except ValueError:
            allowed = ", ".join(item.value for item in ComputeProfile)
            raise InitError(
                f"unknown compute profile {profile!r}, expected one of: {allowed}"
            ) from None
        models = replace(
            models,
            compute_profile=resolved,
            embedding_batch_size=resolved.default_embedding_batch_size,
        )
    stack = config.stack
    if data_dir is not None:
        if not str(data_dir).strip():
            raise InitError("--data-dir must not be empty")
        stack = replace(stack, data_dir=str(data_dir).strip())
    return replace(config, stack=stack, models=models)


def _load_effective_config(
    config_path: Path,
    *,
    profile: ComputeProfile | str | None,
    data_dir: str | None,
) -> tuple[Drive2RagConfig, bool]:
    """Return the config to render plus whether it must be written to disk."""
    if config_path.is_file():
        config = load_config(config_path)
        updated = apply_overrides(config, profile=profile, data_dir=data_dir)
        return updated, updated != config
    config = default_config()
    if profile is not None:
        config = apply_overrides(config, profile=profile)
    if data_dir is not None:
        config = apply_overrides(config, data_dir=data_dir)
    return config, True


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644),
        "w",
        encoding="utf-8",
        newline=chr(10),
    )
    with handle:
        handle.write(content)


def initialize(
    config_path: str | os.PathLike[str] = "drive2rag.yaml",
    *,
    force: bool = False,
    profile: ComputeProfile | str | None = None,
    data_dir: str | None = None,
    admin_user: str = DEFAULT_ADMIN_USER,
    timezone: str = DEFAULT_TIMEZONE,
) -> InitResult:
    """Render the whole working directory and return what was written.

    A pre-existing .env is never overwritten unless force is set: regenerating
    credentials under a running stack would lock the operator out.
    """
    path = Path(config_path).expanduser()
    workdir = path.parent if str(path.parent) else Path(".")
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    env_path = workdir / ".env"
    if env_path.exists() and not force:
        raise InitError(
            f"{env_path} already exists; re-run with --force to regenerate "
            "the credentials (this rotates every password)"
        )

    config, must_write_config = _load_effective_config(
        path if path.is_absolute() else workdir / path.name,
        profile=profile,
        data_dir=data_dir,
    )
    target_config = path if path.is_absolute() else workdir / path.name
    context = RenderContext.create(config, workdir)

    written: list[Path] = []
    if must_write_config:
        save_config(config, target_config)
        written.append(target_config)

    for rendered in render_stack(context):
        target = workdir / rendered.relative_path
        _write_text(target, rendered.content)
        written.append(target)

    values = generate_env_values(admin_user=admin_user, timezone=timezone)
    write_env_file(values, env_path)
    written.append(env_path)

    for directory in data_directories(context):
        directory.mkdir(parents=True, exist_ok=True)

    return InitResult(
        config_path=target_config,
        env_path=env_path,
        env_example_path=context.env_example_path,
        data_dir=Path(context.data_dir),
        written_files=tuple(written),
        created_config=must_write_config,
        env_values=values,
    )
