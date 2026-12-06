"""Command line interface for drive2rag.

All nine commands are live:

* Part 1 (infra): init, up, down, status, prep-docker
* Part 2 (tenant): user add, user remove, mcp-config, doctor

The CLI is a thin shell around the modules: parsing and formatting live here,
every decision lives in drive2rag.infra or drive2rag.tenant where it can be
unit tested offline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from drive2rag import __version__
from drive2rag.config import CONFIG_FILENAME, ConfigError, Drive2RagConfig, load_config
from drive2rag.infra.docker_migrate import (
    MigrationError,
    format_report as format_migration_report,
)
from drive2rag.infra.init_cmd import InitError, initialize
from drive2rag.infra.up_cmd import LifecycleError, StackLifecycle, format_status
from drive2rag.tenant.doctor_cmd import StackDoctor
from drive2rag.tenant.mcp_cmd import CLIENTS, McpConfigError, build_mcp_snippet
from drive2rag.tenant.state import TenantStateError, TenantStore
from drive2rag.tenant.user_cmd import (
    TenantCommandError,
    add_tenant,
    remove_tenant,
)

__all__ = ["app", "main"]

ConfigOption = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        help="Path to the drive2rag.yaml configuration file.",
        show_default=True,
    ),
]

app = typer.Typer(
    name="drive2rag",
    help=(
        "Turn a self-hosted Nextcloud + RAGFlow stack into an agent-ready, "
        "retrieval-only knowledge base."
    ),
    no_args_is_help=True,
    add_completion=False,
)

user_app = typer.Typer(
    help="Manage Nextcloud accounts, RAGFlow datasets and their WebDAV bindings.",
    no_args_is_help=True,
)
app.add_typer(user_app, name="user")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"drive2rag {__version__}")
        raise typer.Exit()


def _workdir(config: Path) -> Path:
    """Return the directory that holds drive2rag.yaml and the compose files."""
    return Path(config).expanduser().resolve().parent


def _load_config(config: Path) -> Drive2RagConfig:
    """Load drive2rag.yaml or exit with a readable error."""
    try:
        return load_config(Path(config).expanduser())
    except ConfigError as error:
        typer.echo(f"drive2rag: {error}", err=True)
        raise typer.Exit(code=1) from None


@app.callback()
def _root(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the installed version and exit.",
    ),
) -> None:
    """drive2rag - retrieval only, no chat model."""


@app.command()
def init(
    config: ConfigOption = Path(CONFIG_FILENAME),
    force: bool = typer.Option(
        False, "--force", help="Overwrite an existing configuration and .env file."
    ),
    profile: str | None = typer.Option(
        None,
        "--profile",
        help="Quick override: cpu, nvidia-turing or nvidia-cuda.",
    ),
    data_dir: str | None = typer.Option(
        None, "--data-dir", help="Quick override of stack.data_dir."
    ),
) -> None:
    """Render the compose files, generate .env credentials and prepare the data dir."""
    try:
        result = initialize(config, force=force, profile=profile, data_dir=data_dir)
    except (InitError, ConfigError) as error:
        typer.echo(f"drive2rag init: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"configuration: {result.config_path}")
    typer.echo(f"environment  : {result.env_path} (mode 0600, values never printed)")
    typer.echo(f"data dir     : {result.data_dir}")
    typer.echo("written files:")
    for path in result.written_files:
        typer.echo(f"  {path}")
    typer.echo("Next: drive2rag up")


@app.command()
def up(
    config: ConfigOption = Path(CONFIG_FILENAME),
    detach: bool = typer.Option(
        True, "--detach/--foreground", help="Run the stacks in the background."
    ),
) -> None:
    """Preflight the host, start Nextcloud then RAGFlow, and wait for health."""
    lifecycle = StackLifecycle(_load_config(config), _workdir(config))
    try:
        steps = lifecycle.up(detach=detach)
    except LifecycleError as error:
        typer.echo(f"drive2rag up: {error}", err=True)
        raise typer.Exit(code=1) from None
    for step in steps:
        typer.echo(f"  ok  {step}")
    report = lifecycle.status()
    endpoints = report["endpoints"]
    typer.echo(f"Nextcloud : {endpoints['nextcloud']}")
    typer.echo(f"RAGFlow   : {endpoints['ragflow']}")
    typer.echo(f"MCP (host): {endpoints['mcp']}")


@app.command()
def down(
    config: ConfigOption = Path(CONFIG_FILENAME),
    volumes: bool = typer.Option(
        False,
        "--volumes",
        help="Also remove the stacks' volumes (data is lost, asked twice).",
    ),
) -> None:
    """Stop both stacks without touching the data directory by default."""

    def _confirm(message: str) -> bool:
        return typer.confirm(message, default=False)

    lifecycle = StackLifecycle(_load_config(config), _workdir(config))
    try:
        steps = lifecycle.down(volumes=volumes, confirm=_confirm if volumes else None)
    except LifecycleError as error:
        typer.echo(f"drive2rag down: {error}", err=True)
        raise typer.Exit(code=1) from None
    for step in steps:
        typer.echo(f"  ok  {step}")


@app.command()
def status(
    config: ConfigOption = Path(CONFIG_FILENAME),
    json_output: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON instead of a table."
    ),
) -> None:
    """Report container health, published ports, model backends and sync state."""
    lifecycle = StackLifecycle(_load_config(config), _workdir(config))
    report = lifecycle.status()
    if json_output:
        typer.echo(json.dumps(report, indent=2, sort_keys=True))
    else:
        typer.echo(format_status(report))


@app.command("prep-docker")
def prep_docker(
    config: ConfigOption = Path(CONFIG_FILENAME),
    dry_run: bool = typer.Option(
        True, "--dry-run/--apply", help="Only report what would be migrated."
    ),
    resume: bool = typer.Option(
        False, "--resume", help="Resume an interrupted data-root migration."
    ),
) -> None:
    """Move the Docker and containerd data roots to a larger volume."""
    from drive2rag.infra.docker_migrate import DockerRootMigrator

    migrator = DockerRootMigrator()
    try:
        report = migrator.run(dry_run=dry_run, resume=resume)
    except MigrationError as error:
        typer.echo(f"drive2rag prep-docker: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(format_migration_report(report))
    if not dry_run and not report.ok:
        raise typer.Exit(code=1)


@user_app.command("add")
def user_add(
    name: str = typer.Argument(..., help="Tenant name, for example alice."),
    config: ConfigOption = Path(CONFIG_FILENAME),
    quota: str = typer.Option(
        "10G", "--quota", help="Nextcloud quota for the account, for example 10G."
    ),
    ragflow_api_key: str | None = typer.Option(
        None,
        "--ragflow-api-key",
        envvar="RAGFLOW_USER_API_KEY",
        help="RAGFlow API key for this member (or export RAGFLOW_USER_API_KEY).",
    ),
    display_name: str | None = typer.Option(
        None, "--display-name", help="Optional Nextcloud display name."
    ),
    email: str | None = typer.Option(
        None, "--email", help="Optional email address for the Nextcloud account."
    ),
    no_family_dataset: bool = typer.Option(
        False,
        "--no-family-dataset",
        help="Skip the family_shared (team permission) dataset and its binding.",
    ),
) -> None:
    """Create the account, share the family folder, create datasets and bind WebDAV."""
    tenant_config = _load_config(config)
    try:
        report = add_tenant(
            tenant_config,
            _workdir(config),
            name,
            quota=quota,
            api_key=ragflow_api_key,
            display_name=display_name,
            email=email,
            family_dataset=not no_family_dataset,
        )
    except (TenantCommandError, TenantStateError) as error:
        typer.echo(f"drive2rag user add: {error}", err=True)
        raise typer.Exit(code=1) from None
    except Exception as error:  # pragma: no cover - unexpected service failure
        typer.echo(f"drive2rag user add: {type(error).__name__}: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"tenant {report.name} is ready")
    for line in report.lines():
        typer.echo("  " + line)
    typer.echo("Next: drive2rag mcp-config " + report.name + " --client antigravity")


@user_app.command("remove")
def user_remove(
    name: str = typer.Argument(..., help="Tenant name, for example alice."),
    config: ConfigOption = Path(CONFIG_FILENAME),
    purge_data: bool = typer.Option(
        False,
        "--purge-data",
        help="Also delete the private dataset and the Nextcloud account.",
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Do not ask again when --purge-data is used."
    ),
) -> None:
    """Off-board a tenant: revoke credentials, unbind connectors, optionally purge."""
    tenant_config = _load_config(config)

    def _confirm(message: str) -> bool:
        return typer.confirm(message, default=False)

    try:
        report = remove_tenant(
            tenant_config,
            _workdir(config),
            name,
            purge_data=purge_data,
            confirm=None if yes or not purge_data else _confirm,
        )
    except (TenantCommandError, TenantStateError) as error:
        typer.echo(f"drive2rag user remove: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"tenant {report.name} off-boarded")
    for line in report.lines():
        typer.echo("  " + line)


@app.command("mcp-config")
def mcp_config(
    name: str = typer.Argument(..., help="Tenant name the MCP client should act as."),
    config: ConfigOption = Path(CONFIG_FILENAME),
    client: str = typer.Option(
        "generic",
        "--client",
        help="Target client: antigravity, claude, cursor, dsh or generic.",
    ),
    inline_token: bool = typer.Option(
        False,
        "--inline-token",
        help="Inline the real API key instead of an environment-variable placeholder.",
    ),
    ragflow_api_key: str | None = typer.Option(
        None,
        "--ragflow-api-key",
        envvar="RAGFLOW_USER_API_KEY",
        help="API key used by --inline-token (defaults to the stored key).",
    ),
) -> None:
    """Print a ready-to-paste MCP server snippet for one tenant."""
    tenant_config = _load_config(config)
    try:
        snippet = build_mcp_snippet(
            tenant_config,
            name,
            client=client,
            inline_token=inline_token,
            token=ragflow_api_key,
            store=TenantStore(_workdir(config)),
        )
    except McpConfigError as error:
        typer.echo(f"drive2rag mcp-config: {error}", err=True)
        typer.echo("available clients: " + ", ".join(CLIENTS), err=True)
        raise typer.Exit(code=1) from None
    typer.echo(snippet.text, nl=False)


@app.command()
def doctor(
    config: ConfigOption = Path(CONFIG_FILENAME),
    security_audit: bool = typer.Option(
        False,
        "--security-audit",
        help="Also run the cross-tenant isolation checks.",
    ),
    user_a: str | None = typer.Option(
        None, "--user-a", help="Victim tenant for --security-audit (defaults to the first)."
    ),
    user_b: str | None = typer.Option(
        None, "--user-b", help="Attacker tenant for --security-audit (defaults to the second)."
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Emit the report as JSON."
    ),
) -> None:
    """Check stack health and, optionally, cross-tenant retrieval isolation."""
    tenant_config = _load_config(config)
    stack_doctor = StackDoctor(tenant_config, _workdir(config))
    try:
        report = stack_doctor.run(
            security_audit=security_audit, user_a=user_a, user_b=user_b
        )
    finally:
        stack_doctor.close()
    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        for line in report.lines():
            typer.echo(line)
        typer.echo(
            "doctor: "
            + ("PASS" if report.ok else "FAIL")
            + " ("
            + str(len(report.failures))
            + " failure(s), "
            + str(len(report.warnings))
            + " warning(s))"
        )
    if not report.ok:
        raise typer.Exit(code=1)


def main() -> None:  # pragma: no cover - console entry point
    """Console script entry point."""
    app()


if __name__ == "__main__":  # pragma: no cover - module execution
    main()
