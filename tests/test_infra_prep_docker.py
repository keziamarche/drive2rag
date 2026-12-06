"""Offline tests for the 'drive2rag prep-docker' data-root migration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from drive2rag.infra.docker_migrate import (
    DockerRootMigrator,
    MigrationError,
    MigrationPlan,
    format_report,
)
from drive2rag.infra.up_cmd import CommandResult


@pytest.fixture(autouse=True)
def _fake_rsync(monkeypatch):
    """Pretend rsync and systemctl exist so CI passes on any host."""
    monkeypatch.setattr(
        "drive2rag.infra.docker_migrate.shutil.which",
        lambda name: "/usr/bin/" + name,
    )


STAMP = "20260101-000000"
BIG = 2_000_000_000


class FakeFilesystem:
    """In-memory filesystem with the small surface the migrator needs."""

    def __init__(self, *, files=None, dirs=None, free=100 * 1024**3) -> None:
        self.files = dict(files or {})
        self.dirs = set(dirs or [])
        self.free = free
        self.writes: list[tuple[str, str]] = []
        self.renames: list[tuple[str, str]] = []

    def exists(self, path: Path) -> bool:
        return Path(path) in self.files or Path(path) in self.dirs

    def is_dir(self, path: Path) -> bool:
        return Path(path) in self.dirs

    def mkdir(self, path: Path) -> None:
        self.dirs.add(Path(path))

    def rename(self, source: Path, target: Path) -> None:
        self.renames.append((str(source), str(target)))
        if Path(source) in self.dirs:
            self.dirs.remove(Path(source))
            self.dirs.add(Path(target))
        if Path(source) in self.files:
            self.files[Path(target)] = self.files.pop(Path(source))

    def read_text(self, path: Path) -> str | None:
        return self.files.get(Path(path))

    def write_text(self, path: Path, text: str, *, mode: int = 0o644) -> None:
        self.writes.append((str(path), text))
        self.files[Path(path)] = text

    def disk_free(self, path: Path) -> int:
        return self.free


class FakeRunner:
    def __init__(self, handler=None) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.handler = handler

    def run(self, argv, *, check=True, timeout=None, input_text=None):  # noqa: ANN001
        argv = tuple(argv)
        self.calls.append(argv)
        result = self.handler(argv) if self.handler is not None else None
        if result is None:
            result = CommandResult(argv, 0, "", "")
        if check and result.returncode != 0:
            raise MigrationError("fake command failure: " + " ".join(argv))
        return result

    def find(self, *needles: str) -> list[tuple[str, ...]]:
        return [call for call in self.calls if all(n in " ".join(call) for n in needles)]


def make_plan(tmp_path: Path) -> MigrationPlan:
    return MigrationPlan(
        old_docker=tmp_path / "var-lib-docker",
        new_docker=tmp_path / "data-docker",
        old_containerd=tmp_path / "var-lib-containerd",
        new_containerd=tmp_path / "data-containerd",
        daemon_json=tmp_path / "etc" / "docker" / "daemon.json",
        containerd_config=tmp_path / "etc" / "containerd" / "config.toml",
        data_mount=tmp_path / "data",
        expected_containers=(),
    )


def make_filesystem(tmp_path: Path, plan: MigrationPlan) -> FakeFilesystem:
    return FakeFilesystem(
        files={
            plan.daemon_json: '{"log-driver": "json-file"}',
            plan.containerd_config: 'version = 2\nroot = "/var/lib/containerd"\n',
            plan.new_containerd / "io.containerd.metadata.v1.bolt": "",
        },
        dirs={
            plan.old_docker,
            plan.old_containerd,
            plan.data_mount,
        },
    )


def make_runner(plan: MigrationPlan) -> FakeRunner:
    def handler(argv):  # noqa: ANN001
        argv = tuple(argv)
        if argv[:2] == ("du", "-sb"):
            return CommandResult(argv, 0, str(BIG) + "\t" + argv[2], "")
        if argv[:3] == ("docker", "info", "--format"):
            return CommandResult(argv, 0, str(plan.new_docker), "")
        return None

    return FakeRunner(handler)


def make_migrator(tmp_path: Path, *, euid: int = 0, free: int | None = None):
    plan = make_plan(tmp_path)
    filesystem = make_filesystem(tmp_path, plan)
    if free is not None:
        filesystem.free = free
    runner = make_runner(plan)
    migrator = DockerRootMigrator(
        runner=runner,
        plan=plan,
        filesystem=filesystem,
        echo=lambda _message: None,
        platform_name="Linux",
        euid=euid,
        stamp=STAMP,
    )
    return migrator, plan, filesystem, runner


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------


def test_dry_run_is_the_default_and_changes_nothing(tmp_path) -> None:
    migrator, plan, filesystem, runner = make_migrator(tmp_path)

    report = migrator.run(dry_run=True)

    assert report.dry_run is True
    assert report.verified_root is None
    assert report.ok is True
    assert runner.calls == []
    assert filesystem.writes == []
    assert filesystem.renames == []
    names = [step.name for step in report.steps]
    assert names == [
        "stop-services",
        "sync-docker-root",
        "sync-containerd-root",
        "configure-daemon",
        "configure-containerd",
        "backup-old-roots",
        "start-services",
    ]


def test_format_report_shows_the_plan(tmp_path) -> None:
    migrator, _plan, _filesystem, _runner = make_migrator(tmp_path)

    text = format_report(migrator.run(dry_run=True))

    assert "dry run" in text
    assert "rsync" in text
    assert "configure-daemon" in text
    assert "--apply" in text


def test_dry_run_warns_when_not_root(tmp_path) -> None:
    migrator, _plan, _filesystem, _runner = make_migrator(tmp_path, euid=1000)

    report = migrator.run(dry_run=True)

    assert any("root" in warning for warning in report.warnings)
    assert report.ok is True


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def test_apply_refuses_to_run_as_non_root(tmp_path) -> None:
    migrator, _plan, _filesystem, _runner = make_migrator(tmp_path, euid=1000)

    with pytest.raises(MigrationError, match="preflight failed"):
        migrator.run(dry_run=False)


def test_apply_refuses_when_data_volume_is_too_small(tmp_path) -> None:
    migrator, _plan, _filesystem, _runner = make_migrator(tmp_path, free=1024)

    with pytest.raises(MigrationError, match="preflight failed"):
        migrator.run(dry_run=False)


def test_apply_migrates_both_roots_and_configures_both_daemons(tmp_path) -> None:
    migrator, plan, filesystem, runner = make_migrator(tmp_path)

    report = migrator.run(dry_run=False)

    assert report.verified_root == str(plan.new_docker)
    assert report.ok is True

    # both roots were synced with rsync
    rsync_calls = runner.find("rsync")
    assert len(rsync_calls) == 2
    joined = " ".join(" ".join(call) for call in rsync_calls)
    assert str(plan.old_docker) in joined and str(plan.new_docker) in joined
    assert str(plan.old_containerd) in joined and str(plan.new_containerd) in joined

    # daemon.json points at the new docker root and keeps existing keys
    assert plan.daemon_json in filesystem.files
    daemon = json.loads(filesystem.files[plan.daemon_json])
    assert daemon["data-root"] == str(plan.new_docker)
    assert daemon["log-driver"] == "json-file"

    # containerd config points at the new containerd root
    containerd = filesystem.files[plan.containerd_config]
    assert 'root = "' + str(plan.new_containerd) + '"' in containerd
    assert "/var/lib/containerd" not in containerd

    # the old roots are renamed, never deleted
    renamed = [target for _source, target in filesystem.renames]
    assert str(plan.old_docker) + ".bak-" + STAMP in renamed
    assert str(plan.old_containerd) + ".bak-" + STAMP in renamed

    # daemons were stopped before the copy and started afterwards
    stops = runner.find("systemctl", "stop")
    starts = runner.find("systemctl", "start")
    assert stops and starts
    first_rsync = min(i for i, call in enumerate(runner.calls) if "rsync" in " ".join(call))
    stop_index = min(i for i, call in enumerate(runner.calls) if "systemctl" in " ".join(call) and "stop" in " ".join(call))
    assert stop_index < first_rsync


def test_apply_checks_containerd_metadata(tmp_path) -> None:
    plan = make_plan(tmp_path)
    filesystem = make_filesystem(tmp_path, plan)
    filesystem.dirs.add(plan.new_containerd)
    filesystem.files[plan.new_containerd / "io.containerd.metadata.v1.bolt"] = ""
    runner = make_runner(plan)
    migrator = DockerRootMigrator(
        runner=runner,
        plan=plan,
        filesystem=filesystem,
        echo=lambda _message: None,
        platform_name="Linux",
        euid=0,
        stamp=STAMP,
    )

    report = migrator.run(dry_run=False)

    assert report.ok is True


def test_apply_fails_without_containerd_metadata(tmp_path) -> None:
    migrator, plan, filesystem, _runner = make_migrator(tmp_path)
    del filesystem.files[plan.new_containerd / "io.containerd.metadata.v1.bolt"]

    with pytest.raises(MigrationError, match="containerd metadata missing"):
        migrator.run(dry_run=False)


def test_apply_raises_when_rsync_copy_looks_truncated(tmp_path) -> None:
    plan = make_plan(tmp_path)
    filesystem = make_filesystem(tmp_path, plan)

    def handler(argv):  # noqa: ANN001
        argv = tuple(argv)
        if argv[:2] == ("du", "-sb"):
            if str(plan.old_docker) == argv[2]:
                return CommandResult(argv, 0, "1000000000\t" + argv[2], "")
            return CommandResult(argv, 0, "1000\t" + argv[2], "")
        if argv[:3] == ("docker", "info", "--format"):
            return CommandResult(argv, 0, str(plan.new_docker), "")
        return None

    migrator = DockerRootMigrator(
        runner=FakeRunner(handler),
        plan=plan,
        filesystem=filesystem,
        echo=lambda _message: None,
        platform_name="Linux",
        euid=0,
        stamp=STAMP,
    )

    with pytest.raises(MigrationError, match="suspiciously small"):
        migrator.run(dry_run=False)


def test_resume_skips_a_root_that_is_already_complete(tmp_path) -> None:
    plan = make_plan(tmp_path)
    filesystem = make_filesystem(tmp_path, plan)
    filesystem.dirs.add(plan.new_docker)

    def handler(argv):  # noqa: ANN001
        argv = tuple(argv)
        if argv[:2] == ("du", "-sb"):
            return CommandResult(argv, 0, str(BIG) + "\t" + argv[2], "")
        if argv[:3] == ("docker", "info", "--format"):
            return CommandResult(argv, 0, str(plan.new_docker), "")
        return None

    runner = FakeRunner(handler)
    migrator = DockerRootMigrator(
        runner=runner,
        plan=plan,
        filesystem=filesystem,
        echo=lambda _message: None,
        platform_name="Linux",
        euid=0,
        stamp=STAMP,
    )

    report = migrator.run(dry_run=False, resume=True)

    docker_sync = [step for step in report.steps if step.name == "sync-docker-root"][0]
    assert docker_sync.skipped is True
    assert "resume" in docker_sync.detail
    rsync_calls = runner.find("rsync")
    assert len(rsync_calls) == 1  # only the containerd root was still copied


def test_missing_source_and_target_is_an_error(tmp_path) -> None:
    plan = make_plan(tmp_path)
    filesystem = make_filesystem(tmp_path, plan)
    filesystem.dirs.discard(plan.old_docker)
    filesystem.dirs.discard(plan.old_containerd)
    migrator = DockerRootMigrator(
        runner=make_runner(plan),
        plan=plan,
        filesystem=filesystem,
        echo=lambda _message: None,
        platform_name="Linux",
        euid=0,
        stamp=STAMP,
    )

    with pytest.raises(MigrationError, match="neither"):
        migrator.run(dry_run=False)


def test_missing_source_but_existing_target_is_a_skip(tmp_path) -> None:
    plan = make_plan(tmp_path)
    filesystem = make_filesystem(tmp_path, plan)
    filesystem.dirs.discard(plan.old_docker)
    filesystem.dirs.add(plan.new_docker)
    filesystem.dirs.add(plan.new_containerd)
    filesystem.files[plan.new_containerd / "io.containerd.metadata.v1.bolt"] = ""
    migrator = DockerRootMigrator(
        runner=make_runner(plan),
        plan=plan,
        filesystem=filesystem,
        echo=lambda _message: None,
        platform_name="Linux",
        euid=0,
        stamp=STAMP,
    )

    report = migrator.run(dry_run=False)

    skipped = [step for step in report.steps if step.name == "sync-docker-root"][0]
    assert skipped.skipped is True
