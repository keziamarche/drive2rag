"""Implementation of the 'drive2rag up', 'down' and 'status' commands.

Everything is driven through an injectable command runner and HTTP probe so the
whole lifecycle can be unit tested offline, without Docker and without a host.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from drive2rag.config import Drive2RagConfig
from drive2rag.infra.templates import (
    COMPOSE_FILENAME,
    MIN_VM_MAX_MAP_COUNT,
    NEXTCLOUD_STACK_DIR,
    RAGFLOW_STACK_DIR,
    RenderContext,
)

__all__ = [
    "CheckResult",
    "CommandError",
    "CommandResult",
    "CommandRunner",
    "LifecycleError",
    "MIN_FREE_DISK_BYTES",
    "PreflightError",
    "StackLifecycle",
    "SubprocessRunner",
    "UrllibProbe",
    "WaitOptions",
    "format_status",
]

#: Refuse to start a stack when the data volume is nearly full. Elasticsearch
#: alone needs several gigabytes for indices plus a watermark margin.
MIN_FREE_DISK_BYTES = 10 * 1024 * 1024 * 1024

#: Hard timeouts for external commands, in seconds.
COMPOSE_UP_TIMEOUT = 1800.0
COMPOSE_DOWN_TIMEOUT = 600.0
OCC_TIMEOUT = 180.0
PROBE_TIMEOUT = 5.0

DEFAULT_WAIT = None  # replaced below by WaitOptions()


class LifecycleError(RuntimeError):
    """Raised when a lifecycle step cannot be completed."""


class PreflightError(LifecycleError):
    """Raised when the host is not ready to start the stacks."""


class CommandError(LifecycleError):
    """Raised when an external command exits with a non-zero status."""


@dataclass(frozen=True)
class WaitOptions:
    """How long to wait for a service to become ready."""

    timeout_seconds: float = 900.0
    interval_seconds: float = 2.0


@dataclass(frozen=True)
class CommandResult:
    """Outcome of one external command."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def detail(self) -> str:
        text = (self.stderr or self.stdout or "").strip()
        return text.splitlines()[-1] if text else f"exit code {self.returncode}"


class CommandRunner(Protocol):
    """Minimal command runner protocol; tests substitute a fake."""

    def run(
        self,
        argv: Sequence[str],
        *,
        check: bool = True,
        timeout: float | None = None,
        input_text: str | None = None,
    ) -> CommandResult: ...


class HttpProbe(Protocol):
    """Minimal HTTP probe protocol; tests substitute a fake."""

    def fetch(self, url: str, *, timeout: float = PROBE_TIMEOUT) -> tuple[int, str] | None: ...


class SubprocessRunner:
    """Run commands with subprocess, capturing text output."""

    def run(
        self,
        argv: Sequence[str],
        *,
        check: bool = True,
        timeout: float | None = None,
        input_text: str | None = None,
    ) -> CommandResult:
        completed = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout,
            input=input_text,
        )
        result = CommandResult(
            argv=tuple(argv),
            returncode=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
        )
        if check and not result.ok:
            raise CommandError(
                "command failed: " + " ".join(result.argv) + " (" + result.detail() + ")"
            )
        return result


class UrllibProbe:
    """Fetch a URL with urllib, returning (status, body) or None."""

    def fetch(self, url: str, *, timeout: float = PROBE_TIMEOUT) -> tuple[int, str] | None:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                body = response.read(65536).decode("utf-8", "replace")
                return int(response.status), body
        except (urllib.error.URLError, OSError, ValueError):
            return None


@dataclass(frozen=True)
class CheckResult:
    """One preflight check."""

    name: str
    ok: bool
    detail: str
    fatal: bool = True


def _console_confirm(message: str, *, default: bool = False) -> bool:
    suffix = " [Y/n] " if default else " [y/N] "
    answer = input(message + suffix).strip().lower()
    if not answer:
        return default
    return answer in ("y", "yes")


def _parse_compose_ps(stdout: str) -> list[dict[str, Any]]:
    """Parse 'docker compose ps --format json' output (JSON lines or array)."""
    text = stdout.strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return []
        return [item for item in payload if isinstance(item, dict)]
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _container_names(row: Mapping[str, Any]) -> str:
    for key in ("Name", "Names", "name"):
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    return "?"


class StackLifecycle:
    """Drive both stacks from a rendered working directory."""

    def __init__(
        self,
        config: Drive2RagConfig,
        workdir: str | os.PathLike[str],
        *,
        runner: CommandRunner | None = None,
        probe: HttpProbe | None = None,
        echo: Callable[[str], None] = print,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        disk_usage: Callable[[str | os.PathLike[str]], Any] = shutil.disk_usage,
        vm_max_map_count: int | None = None,
    ) -> None:
        self.config = config
        self.workdir = Path(workdir)
        self.context = RenderContext.create(config, self.workdir)
        self.runner = runner if runner is not None else SubprocessRunner()
        self.probe = probe if probe is not None else UrllibProbe()
        self.echo = echo
        self.sleep = sleep
        self.clock = clock
        self.disk_usage = disk_usage
        self._vm_max_map_count = vm_max_map_count

    # -- paths --------------------------------------------------------------

    @property
    def env_path(self) -> Path:
        return self.context.env_path

    def stack_directory(self, stack: str) -> Path:
        return self.workdir / stack

    def compose_file(self, stack: str) -> Path:
        return self.stack_directory(stack) / COMPOSE_FILENAME

    def compose_argv(self, stack: str, *args: str) -> list[str]:
        directory = self.stack_directory(stack)
        return [
            "docker",
            "compose",
            "--project-directory",
            str(directory),
            "--env-file",
            str(self.env_path),
            "-f",
            str(directory / COMPOSE_FILENAME),
            *args,
        ]

    # -- preflight ----------------------------------------------------------

    def _docker_version(self) -> str:
        result = self.runner.run(
            ["docker", "version", "--format", "{{.Server.Version}}"], check=False
        )
        return result.stdout.strip() if result.ok else ""

    def _compose_version(self) -> str:
        result = self.runner.run(["docker", "compose", "version", "--short"], check=False)
        return result.stdout.strip() if result.ok else ""

    def _read_vm_max_map_count(self) -> int | None:
        if self._vm_max_map_count is not None:
            return self._vm_max_map_count
        if platform.system() != "Linux":
            return None
        try:
            raw = Path("/proc/sys/vm/max_map_count").read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            return int(raw.strip())
        except ValueError:
            return None

    def check_vm_max_map_count(self) -> CheckResult:
        value = self._read_vm_max_map_count()
        if value is None:
            return CheckResult(
                "vm.max_map_count",
                True,
                "not applicable on this platform (Docker Desktop runs the Linux VM)",
                fatal=False,
            )
        if value < MIN_VM_MAX_MAP_COUNT:
            return CheckResult(
                "vm.max_map_count",
                False,
                "current " + str(value) + ", Elasticsearch needs >= "
                + str(MIN_VM_MAX_MAP_COUNT)
                + " (run: sudo sysctl -w vm.max_map_count="
                + str(MIN_VM_MAX_MAP_COUNT)
                + ")",
            )
        return CheckResult("vm.max_map_count", True, "current " + str(value))

    def check_data_directory(self) -> CheckResult:
        root = Path(self.context.data_dir)
        if not root.exists():
            return CheckResult(
                "data-dir",
                False,
                str(root) + " does not exist yet (run: drive2rag init)",
            )
        try:
            usage = self.disk_usage(root)
        except OSError as error:
            return CheckResult("data-dir", False, "cannot inspect " + str(root) + ": " + str(error))
        free = int(getattr(usage, "free", 0))
        if free < MIN_FREE_DISK_BYTES:
            return CheckResult(
                "data-dir",
                False,
                str(root)
                + " has only "
                + str(free // (1024 * 1024))
                + " MiB free, at least "
                + str(MIN_FREE_DISK_BYTES // (1024 * 1024 * 1024))
                + " GiB required",
            )
        return CheckResult(
            "data-dir", True, str(root) + " (" + str(free // (1024 * 1024 * 1024)) + " GiB free)"
        )

    def check_generated_files(self) -> CheckResult:
        missing = [
            str(path)
            for path in (
                self.compose_file(NEXTCLOUD_STACK_DIR),
                self.compose_file(RAGFLOW_STACK_DIR),
                self.env_path,
            )
            if not path.is_file()
        ]
        if missing:
            return CheckResult(
                "rendered-files",
                False,
                "missing " + ", ".join(missing) + " (run: drive2rag init)",
            )
        return CheckResult("rendered-files", True, "compose files and .env present")

    def preflight(self) -> tuple[CheckResult, ...]:
        """Run every host preflight check once and return the results."""
        docker_version = self._docker_version()
        compose_version = self._compose_version()
        checks = [
            CheckResult(
                "docker-daemon",
                bool(docker_version),
                "server " + docker_version if docker_version else "docker daemon not reachable",
            ),
            CheckResult(
                "docker-compose",
                bool(compose_version),
                "v" + compose_version if compose_version else "docker compose plugin not available",
            ),
            self.check_vm_max_map_count(),
            self.check_generated_files(),
            self.check_data_directory(),
        ]
        return tuple(checks)

    def _fatal_failures(self, checks: Sequence[CheckResult]) -> list[CheckResult]:
        return [check for check in checks if check.fatal and not check.ok]

    # -- readiness ----------------------------------------------------------

    def wait_for_nextcloud(self, *, options: WaitOptions | None = None) -> None:
        options = options or WaitOptions()
        url = "http://127.0.0.1:" + str(self.config.stack.nextcloud_http_port) + "/status.php"
        deadline = self.clock() + options.timeout_seconds
        while True:
            payload = self.probe.fetch(url, timeout=PROBE_TIMEOUT)
            if payload is not None and payload[0] == 200:
                try:
                    document = json.loads(payload[1])
                except json.JSONDecodeError:
                    document = {}
                if isinstance(document, dict) and document.get("installed") is True:
                    return
            if self.clock() >= deadline:
                raise LifecycleError(
                    "Nextcloud did not become ready within "
                    + str(int(options.timeout_seconds))
                    + "s (checked "
                    + url
                    + ")"
                )
            self.sleep(options.interval_seconds)

    def wait_for_ragflow(self, *, options: WaitOptions | None = None) -> None:
        options = options or WaitOptions()
        url = "http://127.0.0.1:" + str(self.config.stack.ragflow_http_port) + "/"
        deadline = self.clock() + options.timeout_seconds
        while True:
            payload = self.probe.fetch(url, timeout=PROBE_TIMEOUT)
            if payload is not None and payload[0] == 200:
                return
            if self.clock() >= deadline:
                raise LifecycleError(
                    "RAGFlow did not become ready within "
                    + str(int(options.timeout_seconds))
                    + "s (checked "
                    + url
                    + ")"
                )
            self.sleep(options.interval_seconds)

    # -- occ ----------------------------------------------------------------

    def _admin_user(self) -> str:
        for var in ("NEXTCLOUD_ADMIN_USER",):
            value = os.environ.get(var)
            if value:
                return value
        return "admin"

    def occ_argv(self, *args: str) -> list[str]:
        return ["docker", "exec", "-u", "www-data", "nextcloud", "php", "occ", *args]

    def run_occ(self, *args: str, check: bool = True) -> CommandResult:
        return self.runner.run(self.occ_argv(*args), check=check, timeout=OCC_TIMEOUT)

    def tune_nextcloud(self) -> tuple[str, ...]:
        """Apply the production tuning and the family folder bootstrap."""
        admin = self._admin_user()
        executed: list[str] = []
        steps = (
            ("background:cron",),
            ("config:system:set", "trusted_domains", "1", "--value=nextcloud"),
            (
                "config:system:set",
                "overwrite.cli.url",
                "--value=http://127.0.0.1:" + str(self.config.stack.nextcloud_http_port),
            ),
        )
        for step in steps:
            self.run_occ(*step)
            executed.append("occ " + " ".join(step))
        group = self.run_occ("group:add", "family", check=False)
        executed.append("occ group:add family (" + ("created" if group.ok else "already exists") + ")")
        folder = "/var/www/html/data/" + admin + "/files/FamilyShared"
        mkdir = self.runner.run(
            ["docker", "exec", "-u", "www-data", "nextcloud", "mkdir", "-p", folder],
            check=False,
            timeout=OCC_TIMEOUT,
        )
        if not mkdir.ok:
            raise CommandError(
                "cannot create " + folder + " (" + mkdir.detail() + ")"
            )
        executed.append("mkdir " + folder)
        self.run_occ("files:scan", "--path=" + admin + "/files/FamilyShared")
        executed.append("occ files:scan --path=" + admin + "/files/FamilyShared")
        return tuple(executed)

    # -- up / down ----------------------------------------------------------

    def _compose_up(self, stack: str, *, detach: bool) -> None:
        args = ["up", "-d"] if detach else ["up"]
        self.echo("starting " + stack + " stack ...")
        self.runner.run(self.compose_argv(stack, *args), check=True, timeout=COMPOSE_UP_TIMEOUT)

    def up(self, *, detach: bool = True, wait: bool = True) -> tuple[str, ...]:
        """Preflight the host, start Nextcloud, tune it, then start RAGFlow."""
        checks = self.preflight()
        failures = self._fatal_failures(checks)
        if failures:
            lines = ["preflight failed:"]
            lines.extend("  - " + check.name + ": " + check.detail for check in failures)
            raise PreflightError(chr(10).join(lines))

        steps: list[str] = []
        self._compose_up(NEXTCLOUD_STACK_DIR, detach=detach)
        steps.append("nextcloud started")
        if wait:
            self.wait_for_nextcloud()
            steps.append("nextcloud ready")
            for step in self.tune_nextcloud():
                steps.append(step)
        self._compose_up(RAGFLOW_STACK_DIR, detach=detach)
        steps.append("ragflow started")
        if wait:
            self.wait_for_ragflow()
            steps.append("ragflow ready")
        return tuple(steps)

    def down(
        self,
        *,
        volumes: bool = False,
        confirm: Callable[[str], bool] | None = None,
    ) -> tuple[str, ...]:
        """Stop both stacks. Removing volumes needs two explicit confirmations."""
        if volumes:
            ask = confirm if confirm is not None else _console_confirm
            first = ask(
                "Remove ALL drive2rag volumes? Every document, account and index will be deleted."
            )
            if not first:
                raise LifecycleError("aborted: volume removal was not confirmed")
            second = ask("This cannot be undone. Remove the volumes anyway?")
            if not second:
                raise LifecycleError("aborted: volume removal was not confirmed twice")
        steps: list[str] = []
        for stack in (RAGFLOW_STACK_DIR, NEXTCLOUD_STACK_DIR):
            args = ["down"]
            if volumes:
                args.append("--volumes")
            self.echo("stopping " + stack + " stack ...")
            self.runner.run(self.compose_argv(stack, *args), check=True, timeout=COMPOSE_DOWN_TIMEOUT)
            steps.append(stack + " stopped")
        return tuple(steps)

    # -- status -------------------------------------------------------------

    def _network_present(self) -> bool:
        result = self.runner.run(
            ["docker", "network", "inspect", self.config.stack.shared_network, "--format", "{{.Name}}"],
            check=False,
        )
        return result.ok

    def _stack_rows(self, stack: str) -> list[dict[str, Any]]:
        result = self.runner.run(self.compose_argv(stack, "ps", "--format", "json"), check=False)
        if not result.ok:
            return []
        rows = _parse_compose_ps(result.stdout)
        summary: list[dict[str, Any]] = []
        for row in rows:
            summary.append(
                {
                    "name": _container_names(row),
                    "service": str(row.get("Service") or row.get("service") or ""),
                    "state": str(row.get("State") or row.get("state") or ""),
                    "health": str(row.get("Health") or row.get("health") or ""),
                }
            )
        return summary

    def status(self) -> dict[str, Any]:
        """Collect a machine readable status snapshot; never raises."""
        docker_version = self._docker_version()
        compose_version = self._compose_version()
        vm_value = self._read_vm_max_map_count()
        report: dict[str, Any] = {
            "workdir": str(self.workdir),
            "docker": {
                "available": bool(docker_version),
                "server_version": docker_version,
                "compose_version": compose_version,
            },
            "host": {
                "vm_max_map_count": vm_value,
                "vm_max_map_count_ok": (
                    True if vm_value is None else vm_value >= MIN_VM_MAX_MAP_COUNT
                ),
            },
            "network": {
                "name": self.config.stack.shared_network,
                "present": self._network_present() if docker_version else False,
            },
            "stacks": {
                NEXTCLOUD_STACK_DIR: self._stack_rows(NEXTCLOUD_STACK_DIR)
                if docker_version
                else [],
                RAGFLOW_STACK_DIR: self._stack_rows(RAGFLOW_STACK_DIR)
                if docker_version
                else [],
            },
            "endpoints": {
                "nextcloud": "http://127.0.0.1:" + str(self.config.stack.nextcloud_http_port),
                "ragflow": "http://127.0.0.1:" + str(self.config.stack.ragflow_http_port),
                "mcp": "http://127.0.0.1:" + str(self.config.stack.ragflow_mcp_port) + "/mcp",
            },
            "models": {
                "compute_profile": self.config.models.compute_profile.value,
                "embed_model": self.config.models.embed_model,
                "rerank_model": self.config.models.rerank_model,
                "embedding_batch_size": self.config.models.embedding_batch_size,
                "chat_llm": "none",
            },
            "env_file": {
                "path": str(self.env_path),
                "present": self.env_path.is_file(),
            },
        }
        return report


def format_status(report: Mapping[str, Any]) -> str:
    """Render the status report as a compact human readable table."""
    lines: list[str] = []
    docker = report.get("docker") or {}
    host = report.get("host") or {}
    network = report.get("network") or {}
    lines.append("drive2rag status")
    lines.append("  workdir          : " + str(report.get("workdir", "")))
    if docker.get("available"):
        lines.append(
            "  docker           : "
            + str(docker.get("server_version", "?"))
            + " (compose v"
            + str(docker.get("compose_version", "?"))
            + ")"
        )
    else:
        lines.append("  docker           : not available")
    vm_value = host.get("vm_max_map_count")
    if vm_value is None:
        lines.append("  vm.max_map_count : n/a on this platform")
    else:
        lines.append(
            "  vm.max_map_count : "
            + str(vm_value)
            + (" (ok)" if host.get("vm_max_map_count_ok") else " (too low)")
        )
    lines.append(
        "  network          : " + str(network.get("name", "")) + (" (present)" if network.get("present") else " (missing)")
    )
    stacks = report.get("stacks") or {}
    for stack in (NEXTCLOUD_STACK_DIR, RAGFLOW_STACK_DIR):
        rows = stacks.get(stack) or []
        lines.append("  " + stack + " : " + str(len(rows)) + " container(s)")
        for row in rows:
            health = row.get("health") or "-"
            lines.append(
                "    "
                + str(row.get("name", "?"))
                + "  "
                + str(row.get("state", "?"))
                + "  "
                + str(health)
            )
    endpoints = report.get("endpoints") or {}
    for name, url in endpoints.items():
        lines.append("  " + name.ljust(8) + "         : " + str(url))
    models = report.get("models") or {}
    lines.append(
        "  models           : "
        + str(models.get("compute_profile", "?"))
        + " (embedding "
        + str(models.get("embed_model", "?"))
        + ", reranker "
        + str(models.get("rerank_model", "?"))
        + ", chat "
        + str(models.get("chat_llm", "none"))
        + ")"
    )
    env_file = report.get("env_file") or {}
    lines.append(
        "  env file         : "
        + str(env_file.get("path", ""))
        + (" (present)" if env_file.get("present") else " (missing)")
    )
    return chr(10).join(lines)
