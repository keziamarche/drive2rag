"""Offline tests for the drive2rag stack lifecycle (up, down, status)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from drive2rag.config import default_config
from drive2rag.infra.up_cmd import (
    MIN_FREE_DISK_BYTES,
    CheckResult,
    CommandError,
    CommandResult,
    LifecycleError,
    PreflightError,
    StackLifecycle,
    WaitOptions,
    format_status,
)


class FakeClock:
    """A monotonic clock that advances on every read."""

    def __init__(self, step: float = 1.0) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class FakeRunner:
    """Command runner that records argv and answers from a handler."""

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
            raise CommandError("fake failure: " + " ".join(argv))
        return result

    def find(self, *needles: str) -> list[tuple[str, ...]]:
        return [call for call in self.calls if all(n in " ".join(call) for n in needles)]


class FakeProbe:
    """HTTP probe returning queued (status, body) payloads."""

    def __init__(self, payloads=None) -> None:
        self.calls: list[str] = []
        self.payloads = list(payloads) if payloads is not None else [(200, '{"installed": true}')]

    def fetch(self, url: str, *, timeout: float = 5.0):  # noqa: ANN001
        self.calls.append(url)
        if not self.payloads:
            return None
        if len(self.payloads) > 1:
            return self.payloads.pop(0)
        return self.payloads[0]


def big_disk(_path) -> SimpleNamespace:  # noqa: ANN001
    return SimpleNamespace(total=200 * 1024**3, used=50 * 1024**3, free=150 * 1024**3)


def make_runner(tmp_path: Path, *, ps_nextcloud: str = "", ps_ragflow: str = "") -> FakeRunner:
    def handler(argv):  # noqa: ANN001
        argv = tuple(argv)
        if argv[:2] == ("docker", "version"):
            return CommandResult(argv, 0, "29.9.3", "")
        if argv[:3] == ("docker", "compose", "version"):
            return CommandResult(argv, 0, "2.39.1", "")
        if argv[:3] == ("docker", "network", "inspect"):
            return CommandResult(argv, 0, "nextcloud_nextcloud-net", "")
        if "ps" in argv:
            joined = " ".join(argv)
            if str(tmp_path / "nextcloud") in joined:
                return CommandResult(argv, 0, ps_nextcloud, "")
            return CommandResult(argv, 0, ps_ragflow, "")
        return None

    return FakeRunner(handler)


def make_lifecycle(
    tmp_path: Path,
    *,
    runner: FakeRunner | None = None,
    probe: FakeProbe | None = None,
    vm_max_map_count: int | None = 262144,
    env_file: bool = True,
) -> StackLifecycle:
    config = default_config()
    (tmp_path / "drive2rag-data").mkdir(parents=True, exist_ok=True)
    for stack in ("nextcloud", "ragflow"):
        directory = tmp_path / stack
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "compose.yaml").write_text("services: {}\n", encoding="utf-8")
    if env_file:
        (tmp_path / ".env").write_text("TZ=UTC\n", encoding="utf-8")
    return StackLifecycle(
        config,
        tmp_path,
        runner=runner if runner is not None else make_runner(tmp_path),
        probe=probe if probe is not None else FakeProbe(),
        echo=lambda _message: None,
        sleep=lambda _seconds: None,
        clock=FakeClock(),
        disk_usage=big_disk,
        vm_max_map_count=vm_max_map_count,
    )


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


def test_preflight_passes_on_a_ready_host(tmp_path) -> None:
    lifecycle = make_lifecycle(tmp_path)

    checks = lifecycle.preflight()

    assert all(check.ok for check in checks)
    assert {check.name for check in checks} >= {
        "docker-daemon",
        "docker-compose",
        "vm.max_map_count",
        "rendered-files",
        "data-dir",
    }


def test_preflight_fails_when_vm_max_map_count_is_too_low(tmp_path) -> None:
    lifecycle = make_lifecycle(tmp_path, vm_max_map_count=65530)

    checks = lifecycle.preflight()

    failing = [check for check in checks if not check.ok]
    assert [check.name for check in failing] == ["vm.max_map_count"]
    assert "262144" in failing[0].detail
    assert "sysctl" in failing[0].detail


def test_preflight_reports_missing_rendered_files(tmp_path) -> None:
    lifecycle = make_lifecycle(tmp_path, env_file=False)

    checks = lifecycle.preflight()

    rendered = [check for check in checks if check.name == "rendered-files"]
    assert rendered and not rendered[0].ok
    assert "drive2rag init" in rendered[0].detail


def test_preflight_reports_low_disk_space(tmp_path) -> None:
    lifecycle = make_lifecycle(tmp_path)
    lifecycle.disk_usage = lambda _path: SimpleNamespace(free=MIN_FREE_DISK_BYTES - 1)

    check = lifecycle.check_data_directory()

    assert not check.ok
    assert "GiB required" in check.detail


def test_up_aborts_before_touching_docker_when_preflight_fails(tmp_path) -> None:
    runner = make_runner(tmp_path)
    lifecycle = make_lifecycle(tmp_path, runner=runner, vm_max_map_count=1)

    with pytest.raises(PreflightError) as error:
        lifecycle.up()

    assert "vm.max_map_count" in str(error.value)
    assert runner.find("up") == []


# ---------------------------------------------------------------------------
# up
# ---------------------------------------------------------------------------


def test_up_starts_nextcloud_tunes_it_then_starts_ragflow(tmp_path) -> None:
    runner = make_runner(tmp_path)
    probe = FakeProbe([(200, '{"installed": true}'), (200, "ok")])
    lifecycle = make_lifecycle(tmp_path, runner=runner, probe=probe)

    steps = lifecycle.up()

    assert steps[0] == "nextcloud started"
    assert "nextcloud ready" in steps
    assert "ragflow started" in steps
    assert steps[-1] == "ragflow ready"

    compose_ups = runner.find("compose", "up")
    assert len(compose_ups) == 2
    nextcloud_up = [call for call in compose_ups if str(tmp_path / "nextcloud") in " ".join(call)]
    ragflow_up = [call for call in compose_ups if str(tmp_path / "ragflow") in " ".join(call)]
    assert nextcloud_up and ragflow_up
    assert runner.calls.index(nextcloud_up[0]) < runner.calls.index(ragflow_up[0])
    assert "-d" in nextcloud_up[0] and "-d" in ragflow_up[0]


def test_up_runs_the_occ_production_tuning(tmp_path) -> None:
    runner = make_runner(tmp_path)
    lifecycle = make_lifecycle(
        tmp_path, runner=runner, probe=FakeProbe([(200, '{"installed": true}'), (200, "ok")])
    )

    steps = lifecycle.up()

    occ_calls = runner.find("occ")
    joined = " ".join(" ".join(call) for call in occ_calls)
    assert "background:cron" in joined
    assert "trusted_domains" in joined
    assert "group:add family" in joined
    assert "files:scan" in joined
    assert any("FamilyShared" in " ".join(call) for call in runner.calls)
    assert any(step.startswith("occ group:add family") for step in steps)


def test_up_waits_for_nextcloud_health_endpoint(tmp_path) -> None:
    probe = FakeProbe([(200, '{"installed": true}'), (200, "ok")])
    lifecycle = make_lifecycle(tmp_path, probe=probe)

    lifecycle.up()

    assert probe.calls[0] == "http://127.0.0.1:8880/status.php"
    assert probe.calls[-1].startswith("http://127.0.0.1:9380")


def test_up_fails_when_nextcloud_never_becomes_ready(tmp_path) -> None:
    lifecycle = make_lifecycle(tmp_path, clock=None) if False else make_lifecycle(tmp_path)
    lifecycle.clock = FakeClock(step=10.0)
    lifecycle.probe = FakeProbe([(503, "")])

    with pytest.raises(LifecycleError, match="did not become ready"):
        lifecycle.wait_for_nextcloud(options=WaitOptions(timeout_seconds=5, interval_seconds=1))


def test_up_uses_the_shared_env_file_for_both_stacks(tmp_path) -> None:
    runner = make_runner(tmp_path)
    lifecycle = make_lifecycle(
        tmp_path, runner=runner, probe=FakeProbe([(200, '{"installed": true}'), (200, "ok")])
    )

    lifecycle.up()

    up_calls = runner.find("compose", "up")
    env_file = str(tmp_path / ".env")
    for call in up_calls:
        assert "--env-file" in call
        assert env_file in call


# ---------------------------------------------------------------------------
# down
# ---------------------------------------------------------------------------


def test_down_without_volumes_never_asks(tmp_path) -> None:
    runner = make_runner(tmp_path)
    lifecycle = make_lifecycle(tmp_path, runner=runner)
    asked: list[str] = []

    steps = lifecycle.down(confirm=lambda message: asked.append(message) or True)

    assert asked == []
    assert steps == ("ragflow stopped", "nextcloud stopped")
    down_calls = runner.find("compose", "down")
    assert len(down_calls) == 2
    assert all("--volumes" not in call for call in down_calls)


def test_down_with_volumes_needs_two_confirmations(tmp_path) -> None:
    runner = make_runner(tmp_path)
    lifecycle = make_lifecycle(tmp_path, runner=runner)
    answers = iter([True, True])
    asked: list[str] = []

    def confirm(message: str) -> bool:
        asked.append(message)
        return next(answers)

    steps = lifecycle.down(volumes=True, confirm=confirm)

    assert len(asked) == 2
    assert steps == ("ragflow stopped", "nextcloud stopped")
    down_calls = runner.find("compose", "down")
    assert all("--volumes" in call for call in down_calls)


@pytest.mark.parametrize("answers", [(False,), (True, False)])
def test_down_aborts_when_volume_removal_is_not_confirmed_twice(tmp_path, answers) -> None:
    runner = make_runner(tmp_path)
    lifecycle = make_lifecycle(tmp_path, runner=runner)
    remaining = list(answers)

    def confirm(_message: str) -> bool:
        return remaining.pop(0)

    with pytest.raises(LifecycleError, match="not confirmed"):
        lifecycle.down(volumes=True, confirm=confirm)
    assert runner.find("compose", "down") == []


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def test_status_reports_both_stacks_and_red_lines(tmp_path) -> None:
    ps_nextcloud = (
        '{"Name":"nextcloud","Service":"app","State":"running","Health":"healthy"}\n'
        '{"Name":"nextcloud-db","Service":"db","State":"running","Health":"healthy"}'
    )
    ps_ragflow = '{"Name":"ragflow","Service":"ragflow","State":"running","Health":"healthy"}'
    runner = make_runner(tmp_path, ps_nextcloud=ps_nextcloud, ps_ragflow=ps_ragflow)
    lifecycle = make_lifecycle(tmp_path, runner=runner)

    report = lifecycle.status()

    assert report["docker"]["available"] is True
    assert report["docker"]["server_version"] == "29.9.3"
    assert report["docker"]["compose_version"] == "2.39.1"
    assert report["host"]["vm_max_map_count_ok"] is True
    assert report["network"]["present"] is True
    assert len(report["stacks"]["nextcloud"]) == 2
    assert report["stacks"]["nextcloud"][0]["health"] == "healthy"
    assert len(report["stacks"]["ragflow"]) == 1
    assert report["models"]["compute_profile"] == "cpu"
    assert report["models"]["chat_llm"] == "none"
    assert report["endpoints"]["mcp"] == "http://127.0.0.1:9382/mcp"
    assert report["env_file"]["present"] is True
    json.dumps(report)  # must stay JSON serialisable


def test_status_survives_a_missing_docker_daemon(tmp_path) -> None:
    def handler(argv):  # noqa: ANN001
        return CommandResult(tuple(argv), 1, "", "Cannot connect to the Docker daemon")

    lifecycle = make_lifecycle(tmp_path, runner=FakeRunner(handler))

    report = lifecycle.status()

    assert report["docker"]["available"] is False
    assert report["stacks"]["nextcloud"] == []
    text = format_status(report)
    assert "not available" in text


def test_format_status_mentions_key_facts(tmp_path) -> None:
    runner = make_runner(
        tmp_path,
        ps_nextcloud='{"Name":"nextcloud","Service":"app","State":"running","Health":"healthy"}',
        ps_ragflow='{"Name":"ragflow","Service":"ragflow","State":"running","Health":"healthy"}',
    )
    lifecycle = make_lifecycle(tmp_path, runner=runner)

    text = format_status(lifecycle.status())

    assert "drive2rag status" in text
    assert "nextcloud" in text
    assert "ragflow" in text
    assert "none" in text
    assert "http://127.0.0.1:9380" in text


def test_status_parses_json_array_output(tmp_path) -> None:
    payload = json.dumps([{"Name": "nextcloud", "Service": "app", "State": "running"}])
    runner = make_runner(tmp_path, ps_nextcloud=payload, ps_ragflow="")
    lifecycle = make_lifecycle(tmp_path, runner=runner)

    report = lifecycle.status()

    assert report["stacks"]["nextcloud"][0]["name"] == "nextcloud"
