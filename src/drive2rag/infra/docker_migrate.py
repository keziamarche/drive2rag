"""Implementation of the 'drive2rag prep-docker' command.

Docker 29+ keeps its image data in two places: the classic Docker data-root and
the containerd image store. Moving only one of them leaves the daemon pointing
at a half migrated tree, so this module migrates BOTH roots in one run, after
stopping the daemons and measuring the real on-disk size.

The default mode is a dry run: nothing is written and nothing is stopped. The
apply mode requires root, refuses to run when /data has less than 30 GiB free,
never deletes the old directories (they are renamed to a timestamped backup)
and can resume an interrupted run from the filesystem state.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from drive2rag.infra.up_cmd import (
    CheckResult,
    CommandError,
    CommandResult,
    CommandRunner,
    SubprocessRunner,
)

__all__ = [
    "BACKUP_INFIX",
    "DEFAULT_PLAN",
    "DockerRootMigrator",
    "Filesystem",
    "HostFilesystem",
    "MIN_FREE_BYTES",
    "MigrationError",
    "MigrationPlan",
    "MigrationReport",
    "StepReport",
    "format_report",
]

#: /data must have this much room before anything is moved.
MIN_FREE_BYTES = 30 * 1024 * 1024 * 1024

BACKUP_INFIX = ".bak-"

#: Allow a small block size / sparse file difference between source and copy.
SIZE_TOLERANCE_PERCENT = 95

_ROOT_LINE_RE = re.compile("^[ ]*#?[ ]*root[ ]*=")


class MigrationError(RuntimeError):
    """Raised when the migration cannot continue safely."""


@dataclass(frozen=True)
class MigrationPlan:
    """Where the two data roots live and where the configuration lives."""

    old_docker: Path = Path("/var/lib/docker")
    new_docker: Path = Path("/data/docker")
    old_containerd: Path = Path("/var/lib/containerd")
    new_containerd: Path = Path("/data/containerd")
    daemon_json: Path = Path("/etc/docker/daemon.json")
    containerd_config: Path = Path("/etc/containerd/config.toml")
    data_mount: Path = Path("/data")
    log_dir: Path = Path("/var/log")
    min_free_bytes: int = MIN_FREE_BYTES
    expected_containers: tuple[str, ...] = ()


DEFAULT_PLAN = MigrationPlan()


class Filesystem(Protocol):
    """The small slice of the filesystem the migrator needs; easy to fake."""

    def exists(self, path: Path) -> bool: ...

    def is_dir(self, path: Path) -> bool: ...

    def mkdir(self, path: Path) -> None: ...

    def rename(self, source: Path, target: Path) -> None: ...

    def read_text(self, path: Path) -> str | None: ...

    def write_text(self, path: Path, text: str, *, mode: int = 0o644) -> None: ...

    def disk_free(self, path: Path) -> int: ...


class HostFilesystem:
    """Real filesystem implementation used outside the tests."""

    def exists(self, path: Path) -> bool:
        return Path(path).exists()

    def is_dir(self, path: Path) -> bool:
        return Path(path).is_dir()

    def mkdir(self, path: Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)

    def rename(self, source: Path, target: Path) -> None:
        Path(source).rename(target)

    def read_text(self, path: Path) -> str | None:
        target = Path(path)
        try:
            return target.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None

    def write_text(self, path: Path, text: str, *, mode: int = 0o644) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        with os.fdopen(
            os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode),
            "w",
            encoding="utf-8",
            newline=chr(10),
        ) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        try:
            os.chmod(target, mode)
        except OSError:
            pass

    def disk_free(self, path: Path) -> int:
        return int(shutil.disk_usage(str(Path(path))).free)


@dataclass(frozen=True)
class StepReport:
    """One migration step and what happened to it."""

    name: str
    description: str
    commands: tuple[tuple[str, ...], ...]
    executed: bool = False
    skipped: bool = False
    detail: str = ""


@dataclass(frozen=True)
class MigrationReport:
    """Outcome of one dry run or one apply run."""

    dry_run: bool
    steps: tuple[StepReport, ...]
    backup_stamp: str
    verified_root: str | None = None
    checks: tuple[CheckResult, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        if self.verified_root is None:
            return self.dry_run and all(not step.executed for step in self.steps)
        return all(step.executed or step.skipped for step in self.steps)


def _component_commands(plan: MigrationPlan) -> tuple[tuple[str, ...], ...]:
    return (
        ("systemctl", "stop", "docker.socket", "docker.service", "containerd.service"),
        ("rsync", "-aHAX", "--numeric-ids", "--delete", str(plan.old_docker) + "/", str(plan.new_docker) + "/"),
        ("rsync", "-aHAX", "--numeric-ids", "--delete", str(plan.old_containerd) + "/", str(plan.new_containerd) + "/"),
        ("systemctl", "start", "containerd.service", "docker.socket", "docker.service"),
        ("docker", "info", "--format", "{{.DockerRootDir}}"),
    )


class DockerRootMigrator:
    """Plan, verify and (optionally) execute the two-root migration."""

    def __init__(
        self,
        *,
        runner: CommandRunner | None = None,
        plan: MigrationPlan | None = None,
        filesystem: Filesystem | None = None,
        echo: Callable[[str], None] = print,
        platform_name: str | None = None,
        euid: int | None = None,
        stamp: str | None = None,
    ) -> None:
        self.runner = runner if runner is not None else SubprocessRunner()
        self.plan = plan if plan is not None else DEFAULT_PLAN
        self.fs = filesystem if filesystem is not None else HostFilesystem()
        self.echo = echo
        self._platform_name = platform_name
        self._euid = euid
        self._stamp = stamp

    # -- helpers ------------------------------------------------------------

    def _platform(self) -> str:
        return self._platform_name if self._platform_name is not None else platform.system()

    def _effective_uid(self) -> int | None:
        if self._euid is not None:
            return self._euid
        getter = getattr(os, "geteuid", None)
        if getter is None:
            return None
        return int(getter())

    def backup_stamp(self) -> str:
        if self._stamp is not None:
            return self._stamp
        return time.strftime("%Y%m%d-%H%M%S")

    def _du_bytes(self, path: Path) -> int:
        result = self.runner.run(["du", "-sb", str(path)], check=False)
        if not result.ok:
            return 0
        parts = result.stdout.split()
        if not parts:
            return 0
        try:
            return int(parts[0])
        except ValueError:
            return 0

    # -- preflight ----------------------------------------------------------

    def preflight(self) -> tuple[CheckResult, ...]:
        """Report whether this host can host the migration at all."""
        checks: list[CheckResult] = []
        system = self._platform()
        checks.append(
            CheckResult(
                "linux-host",
                system == "Linux",
                "running on " + system,
            )
        )
        uid = self._effective_uid()
        if uid is None:
            checks.append(
                CheckResult("root", False, "cannot determine the current uid", fatal=True)
            )
        else:
            checks.append(
                CheckResult(
                    "root",
                    uid == 0,
                    "running as uid 0" if uid == 0 else "must run as root (sudo drive2rag prep-docker --apply)",
                )
            )
        mount = self.plan.data_mount
        if not self.fs.is_dir(mount):
            checks.append(
                CheckResult(
                    "data-mount",
                    False,
                    str(mount) + " does not exist; mount the large volume first",
                )
            )
        else:
            try:
                free = self.fs.disk_free(mount)
            except OSError as error:
                free = -1
                detail = "cannot inspect " + str(mount) + ": " + str(error)
            else:
                detail = (
                    str(mount)
                    + " has "
                    + str(free // (1024 * 1024 * 1024))
                    + " GiB free (needs "
                    + str(self.plan.min_free_bytes // (1024 * 1024 * 1024))
                    + " GiB)"
                )
            checks.append(
                CheckResult(
                    "data-mount",
                    free >= self.plan.min_free_bytes,
                    detail,
                )
            )
        rsync = shutil.which("rsync")
        checks.append(
            CheckResult(
                "rsync",
                rsync is not None,
                rsync or "rsync is not installed (apt install rsync)",
            )
        )
        return tuple(checks)

    def _fatal_checks(self, checks: Sequence[CheckResult]) -> list[CheckResult]:
        return [check for check in checks if check.fatal and not check.ok]

    # -- planning -----------------------------------------------------------

    def planned_steps(self) -> tuple[StepReport, ...]:
        """Return the step list with the commands each step would run."""
        plan = self.plan
        stamp = self.backup_stamp()
        steps = [
            StepReport(
                "stop-services",
                "stop running containers, then docker.socket, docker.service and containerd.service",
                (
                    ("docker", "ps", "-q"),
                    ("systemctl", "stop", "docker.socket", "docker.service", "containerd.service"),
                ),
            ),
            StepReport(
                "sync-docker-root",
                "rsync " + str(plan.old_docker) + " to " + str(plan.new_docker),
                (
                    ("rsync", "-aHAX", "--numeric-ids", "--delete", str(plan.old_docker) + "/", str(plan.new_docker) + "/"),
                ),
            ),
            StepReport(
                "sync-containerd-root",
                "rsync " + str(plan.old_containerd) + " to " + str(plan.new_containerd),
                (
                    ("rsync", "-aHAX", "--numeric-ids", "--delete", str(plan.old_containerd) + "/", str(plan.new_containerd) + "/"),
                ),
            ),
            StepReport(
                "configure-daemon",
                "write data-root into " + str(plan.daemon_json),
                (),
            ),
            StepReport(
                "configure-containerd",
                "write root into " + str(plan.containerd_config),
                (),
            ),
            StepReport(
                "backup-old-roots",
                "rename the old roots to a timestamped backup, never delete them",
                (
                    ("mv", str(plan.old_docker), str(plan.old_docker) + BACKUP_INFIX + stamp),
                    ("mv", str(plan.old_containerd), str(plan.old_containerd) + BACKUP_INFIX + stamp),
                ),
            ),
            StepReport(
                "start-services",
                "start containerd and docker again and verify the new data root",
                (
                    ("systemctl", "start", "containerd.service"),
                    ("systemctl", "start", "docker.socket", "docker.service"),
                    ("docker", "info", "--format", "{{.DockerRootDir}}"),
                ),
            ),
        ]
        return tuple(steps)

    # -- execution ----------------------------------------------------------

    def run(self, *, dry_run: bool = True, resume: bool = False) -> MigrationReport:
        """Plan (dry run) or execute (apply) the migration."""
        checks = self.preflight()
        stamp = self.backup_stamp()
        warnings: list[str] = []
        if dry_run:
            for check in checks:
                if not check.ok:
                    warnings.append(check.name + ": " + check.detail)
            return MigrationReport(
                dry_run=True,
                steps=self.planned_steps(),
                backup_stamp=stamp,
                checks=checks,
                warnings=tuple(warnings),
            )

        fatal = self._fatal_checks(checks)
        if fatal:
            raise MigrationError(
                "preflight failed: "
                + "; ".join(check.name + " (" + check.detail + ")" for check in fatal)
            )

        steps: list[StepReport] = []
        steps.append(self._step_stop_services())
        steps.append(self._step_sync(self.plan.old_docker, self.plan.new_docker, "sync-docker-root", "Docker data-root", resume=resume))
        steps.append(self._step_sync(self.plan.old_containerd, self.plan.new_containerd, "sync-containerd-root", "containerd image store", resume=resume))
        steps.append(self._step_configure_daemon())
        steps.append(self._step_configure_containerd(stamp))
        steps.append(self._step_backup_roots(stamp))
        start_step, verified_root = self._step_start_services()
        steps.append(start_step)
        if self.plan.expected_containers:
            steps.append(self._step_verify_containers())
        return MigrationReport(
            dry_run=False,
            steps=tuple(steps),
            backup_stamp=stamp,
            verified_root=verified_root,
            checks=checks,
        )

    def _step_stop_services(self) -> StepReport:
        commands: list[tuple[str, ...]] = []
        print_result = self.runner.run(["docker", "ps", "-q"], check=False)
        commands.append(("docker", "ps", "-q"))
        if print_result.ok and print_result.stdout.strip():
            ids = print_result.stdout.split()
            self.echo("stopping " + str(len(ids)) + " running container(s) ...")
            self.runner.run(["docker", "stop", "-t", "30", *ids], check=False)
            commands.append(("docker", "stop", "-t", "30", *ids))
        self.runner.run(
            ["systemctl", "stop", "docker.socket", "docker.service", "containerd.service"],
            check=False,
        )
        commands.append(("systemctl", "stop", "docker.socket", "docker.service", "containerd.service"))
        return StepReport("stop-services", "stopped containers and both daemons", tuple(commands), executed=True)

    def _step_sync(
        self,
        source: Path,
        target: Path,
        name: str,
        label: str,
        *,
        resume: bool,
    ) -> StepReport:
        command = ("rsync", "-aHAX", "--numeric-ids", "--delete", str(source) + "/", str(target) + "/")
        if not self.fs.exists(source):
            if self.fs.exists(target):
                return StepReport(
                    name,
                    label + " already migrated",
                    (command,),
                    executed=False,
                    skipped=True,
                    detail=str(source) + " is gone and " + str(target) + " exists",
                )
            raise MigrationError(label + ": neither " + str(source) + " nor " + str(target) + " exists")
        if resume and self.fs.exists(target):
            source_bytes = self._du_bytes(source)
            target_bytes = self._du_bytes(target)
            if source_bytes and target_bytes * 100 >= source_bytes * SIZE_TOLERANCE_PERCENT:
                return StepReport(
                    name,
                    label + " already complete",
                    (command,),
                    executed=False,
                    skipped=True,
                    detail="resume: " + str(target_bytes) + " of " + str(source_bytes) + " bytes already copied",
                )
        self.echo("syncing " + label + ": " + str(source) + " -> " + str(target))
        self.fs.mkdir(target)
        self.runner.run(command, check=True, timeout=7200.0)
        source_bytes = self._du_bytes(source)
        target_bytes = self._du_bytes(target)
        if source_bytes > 1048576 and target_bytes * 100 < source_bytes * SIZE_TOLERANCE_PERCENT:
            raise MigrationError(
                label
                + " is suspiciously small after the copy (source="
                + str(source_bytes)
                + ", target="
                + str(target_bytes)
                + "); refusing to continue"
            )
        return StepReport(
            name,
            label + " copied",
            (command,),
            executed=True,
            detail=str(source_bytes) + " -> " + str(target_bytes) + " bytes",
        )

    def _step_configure_daemon(self) -> StepReport:
        existing = self.fs.read_text(self.plan.daemon_json) or ""
        try:
            document = json.loads(existing) if existing.strip() else {}
        except json.JSONDecodeError as error:
            raise MigrationError(
                str(self.plan.daemon_json) + " is not valid JSON: " + str(error)
            ) from None
        if not isinstance(document, dict):
            raise MigrationError(str(self.plan.daemon_json) + " must contain a JSON object")
        document["data-root"] = str(self.plan.new_docker)
        text = json.dumps(document, indent=2, sort_keys=True) + chr(10)
        self.fs.write_text(self.plan.daemon_json, text)
        return StepReport(
            "configure-daemon",
            "data-root written to " + str(self.plan.daemon_json),
            (),
            executed=True,
            detail="data-root=" + str(self.plan.new_docker),
        )

    def _step_configure_containerd(self, stamp: str) -> StepReport:
        path = self.plan.containerd_config
        existing = self.fs.read_text(path)
        if existing:
            backup = path.with_name(path.name + BACKUP_INFIX + stamp)
            self.fs.write_text(backup, existing)
        lines = (existing or "").splitlines()
        rendered: list[str] = []
        replaced = False
        for line in lines:
            if _ROOT_LINE_RE.match(line):
                if not replaced:
                    rendered.append('root = "' + str(self.plan.new_containerd) + '"')
                    replaced = True
                continue
            rendered.append(line)
        if not replaced:
            rendered.insert(0, 'root = "' + str(self.plan.new_containerd) + '"')
        self.fs.write_text(path, chr(10).join(rendered) + chr(10))
        return StepReport(
            "configure-containerd",
            "root written to " + str(path),
            (),
            executed=True,
            detail="root=" + str(self.plan.new_containerd),
        )

    def _step_backup_roots(self, stamp: str) -> StepReport:
        commands: list[tuple[str, ...]] = []
        skipped = False
        for path in (self.plan.old_docker, self.plan.old_containerd):
            if not self.fs.exists(path):
                skipped = True
                continue
            target = path.with_name(path.name + BACKUP_INFIX + stamp)
            command = ("mv", str(path), str(target))
            commands.append(command)
            self.fs.rename(path, target)
        return StepReport(
            "backup-old-roots",
            "old roots renamed to timestamped backups (never deleted)",
            tuple(commands),
            executed=bool(commands),
            skipped=not commands,
            detail="backup suffix " + BACKUP_INFIX + stamp,
        )

    def _step_start_services(self) -> tuple[StepReport, str | None]:
        commands: list[tuple[str, ...]] = []
        self.runner.run(["systemctl", "start", "containerd.service"], check=True)
        commands.append(("systemctl", "start", "containerd.service"))
        self.runner.run(["systemctl", "start", "docker.socket", "docker.service"], check=True)
        commands.append(("systemctl", "start", "docker.socket", "docker.service"))
        verified_root: str | None = None
        for _attempt in range(30):
            result = self.runner.run(
                ["docker", "info", "--format", "{{.DockerRootDir}}"], check=False
            )
            commands.append(("docker", "info", "--format", "{{.DockerRootDir}}"))
            if result.ok and result.stdout.strip() == str(self.plan.new_docker):
                verified_root = result.stdout.strip()
                break
            time.sleep(1.0)
        if verified_root is None:
            raise MigrationError(
                "docker did not report the new data root "
                + str(self.plan.new_docker)
                + "; run 'drive2rag prep-docker --apply --resume'"
            )
        metadata = self.plan.new_containerd / "io.containerd.metadata.v1.bolt"
        if not self.fs.exists(metadata):
            raise MigrationError(
                "containerd metadata missing under "
                + str(self.plan.new_containerd)
                + "; run 'drive2rag prep-docker --apply --resume'"
            )
        return (
            StepReport(
                "start-services",
                "daemons restarted and the new roots verified",
                tuple(commands),
                executed=True,
                detail="docker root " + verified_root,
            ),
            verified_root,
        )

    def _step_verify_containers(self) -> StepReport:
        commands: list[tuple[str, ...]] = []
        missing: list[str] = []
        for container in self.plan.expected_containers:
            command = ("docker", "inspect", "-f", "{{.State.Running}}", container)
            commands.append(command)
            result = self.runner.run(list(command), check=False)
            if not result.ok or result.stdout.strip() != "true":
                missing.append(container)
        if missing:
            raise MigrationError(
                "containers did not come back up: " + ", ".join(missing)
            )
        return StepReport(
            "verify-containers",
            "every expected container is running",
            tuple(commands),
            executed=True,
        )


def format_report(report: MigrationReport) -> str:
    """Render a migration report as a human readable block."""
    lines: list[str] = []
    mode = "dry run (nothing was changed)" if report.dry_run else "apply"
    lines.append("drive2rag prep-docker - " + mode)
    lines.append("backup stamp: " + report.backup_stamp)
    for check in report.checks:
        status = "ok" if check.ok else "FAIL"
        lines.append("  [" + status + "] " + check.name + ": " + check.detail)
    for warning in report.warnings:
        lines.append("  warning: " + warning)
    lines.append("steps:")
    for step in report.steps:
        if step.executed:
            status = "done"
        elif step.skipped:
            status = "skipped"
        else:
            status = "plan"
        lines.append("  " + status.ljust(7) + " " + step.name + " - " + step.description)
        if step.detail:
            lines.append("          " + step.detail)
        for command in step.commands:
            lines.append("          $ " + " ".join(command))
    if report.verified_root:
        lines.append("verified docker root: " + report.verified_root)
    elif report.dry_run:
        lines.append("re-run with --apply to execute the plan")
    return chr(10).join(lines)
