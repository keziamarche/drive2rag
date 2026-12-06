"""Offline tests for the doctor health checks and the isolation audit."""

from __future__ import annotations

import json

import httpx
import pytest

from drive2rag.config import default_config, save_config
from drive2rag.tenant.doctor_cmd import (
    DOCTOR_FAIL,
    DOCTOR_PASS,
    DOCTOR_SKIP,
    DOCTOR_WARN,
    EXPECTED_CONTAINERS,
    Check,
    StackDoctor,
)
from drive2rag.tenant.ragflow_api import RAGFlowClient
from drive2rag.tenant.state import TenantRecord, TenantStore, api_key_env, app_password_env
from tenant_fakes import FakeDocker, FakeRagFlow


def doctor_workspace(tmp_path):
    config = default_config()
    save_config(config, tmp_path / "drive2rag.yaml")
    (tmp_path / "nextcloud").mkdir()
    (tmp_path / "nextcloud" / "compose.yaml").write_text("name: nextcloud\n", encoding="utf-8")
    (tmp_path / "ragflow").mkdir()
    (tmp_path / "ragflow" / "compose.yaml").write_text("name: ragflow\n", encoding="utf-8")
    (tmp_path / ".env").write_text("NEXTCLOUD_ADMIN_USER=admin\n", encoding="utf-8")
    return config


def doctor_transport(
    *,
    installed: bool = True,
    webdav_status: int = 207,
    ragflow_status: int = 200,
    mcp_status: int = 401,
):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/status.php":
            return httpx.Response(200, json={"installed": installed})
        if path.startswith("/remote.php/dav/files/"):
            return httpx.Response(webdav_status)
        if path == "/remote.php/dav/":
            return httpx.Response(webdav_status)
        if path == "/api/v1/system/version":
            return httpx.Response(200, json={"code": 0, "data": "v0.27.3"})
        if path == "/mcp":
            return httpx.Response(mcp_status)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def make_doctor(tmp_path, *, runner=None, transport=None, **kwargs) -> StackDoctor:
    return StackDoctor(
        doctor_workspace(tmp_path) if not (tmp_path / "nextcloud").exists() else default_config(),
        tmp_path,
        runner=runner or FakeDocker(),
        transport=transport or doctor_transport(),
        **kwargs,
    )


def test_doctor_passes_on_a_healthy_stack(tmp_path) -> None:
    doctor = make_doctor(tmp_path)

    report = doctor.run()

    assert report.ok is True
    assert len(report.checks) == 10
    statuses = {check.name: check.status for check in report.checks}
    assert statuses["docker-daemon"] == DOCTOR_PASS
    assert statuses["containers"] == DOCTOR_PASS
    assert statuses["tei-embed"] == DOCTOR_PASS
    assert statuses["tei-rerank"] == DOCTOR_PASS
    assert statuses["mcp-host-mode"] == DOCTOR_PASS
    assert statuses["mcp-endpoint"] == DOCTOR_PASS
    assert all(check.status == DOCTOR_PASS for check in report.checks)
    doctor.close()


def test_doctor_fails_when_docker_is_unavailable(tmp_path) -> None:
    doctor = make_doctor(tmp_path, runner=FakeDocker(docker_ok=False))

    report = doctor.run()

    statuses = {check.name: check.status for check in report.checks}
    assert statuses["docker-daemon"] == DOCTOR_FAIL
    assert statuses["containers"] == DOCTOR_FAIL
    assert report.ok is False


def test_doctor_reports_missing_containers(tmp_path) -> None:
    runner = FakeDocker(containers=EXPECTED_CONTAINERS[:-1])
    doctor = make_doctor(tmp_path, runner=runner)

    report = doctor.run()

    check = next(item for item in report.checks if item.name == "containers")
    assert check.status == DOCTOR_FAIL
    assert "ragflow-tei-rerank" in check.detail


def test_doctor_warns_on_unhealthy_containers(tmp_path) -> None:
    runner = FakeDocker(container_status="Up 2 minutes (unhealthy)")
    doctor = make_doctor(tmp_path, runner=runner)

    report = doctor.run()

    check = next(item for item in report.checks if item.name == "containers")
    assert check.status == DOCTOR_WARN


def test_doctor_rejects_self_host_mcp_mode(tmp_path) -> None:
    runner = FakeDocker(
        mcp_command=["--enable-mcpserver", "--mcp-mode=self-host", "--mcp-host=0.0.0.0"]
    )
    doctor = make_doctor(tmp_path, runner=runner)

    report = doctor.run()

    check = next(item for item in report.checks if item.name == "mcp-host-mode")
    assert check.status == DOCTOR_FAIL
    assert "self-host" in check.detail
    assert report.ok is False


def test_doctor_rejects_a_disabled_mcp_server(tmp_path) -> None:
    runner = FakeDocker(mcp_command=["--init-model-provider-tables"])
    doctor = make_doctor(tmp_path, runner=runner)

    check = next(
        item for item in doctor.run().checks if item.name == "mcp-host-mode"
    )
    assert check.status == DOCTOR_FAIL
    assert "not enabled" in check.detail


def test_doctor_fails_when_the_mcp_endpoint_does_not_gate(tmp_path) -> None:
    doctor = make_doctor(tmp_path, transport=doctor_transport(mcp_status=200))

    check = next(item for item in doctor.run().checks if item.name == "mcp-endpoint")
    assert check.status == DOCTOR_FAIL
    assert "expected 401" in check.detail


def test_doctor_reports_tei_failures(tmp_path) -> None:
    runner = FakeDocker(tei_outputs={"embed": "err URLError timed out"})
    doctor = make_doctor(tmp_path, runner=runner)

    report = doctor.run()

    embed = next(item for item in report.checks if item.name == "tei-embed")
    rerank = next(item for item in report.checks if item.name == "tei-rerank")
    assert embed.status == DOCTOR_FAIL
    assert "URLError" in embed.detail
    assert rerank.status == DOCTOR_PASS


def test_doctor_fails_when_nextcloud_is_not_installed(tmp_path) -> None:
    doctor = make_doctor(tmp_path, transport=doctor_transport(installed=False))

    check = next(item for item in doctor.run().checks if item.name == "nextcloud-http")
    assert check.status == DOCTOR_FAIL
    assert "installed=false" in check.detail


def test_doctor_checks_webdav_with_a_tenant_app_password(tmp_path) -> None:
    doctor_workspace(tmp_path)
    store = TenantStore(tmp_path)
    store.upsert(
        TenantRecord(
            name="alice",
            nextcloud_username="alice",
            stage="complete",
            personal_dataset_id="ds-1",
        )
    )
    store.set_secrets(
        {api_key_env("alice"): "key-alice", app_password_env("alice"): "APP" + "p" * 60}
    )

    passing = make_doctor(tmp_path, store=store)
    check = next(
        item for item in passing.run().checks if item.name == "nextcloud-webdav"
    )
    assert check.status == DOCTOR_PASS
    assert "alice" in check.detail
    passing.close()

    failing = make_doctor(tmp_path, store=store, transport=doctor_transport(webdav_status=401))
    check = next(
        item for item in failing.run().checks if item.name == "nextcloud-webdav"
    )
    assert check.status == DOCTOR_FAIL
    failing.close()


def test_doctor_report_serialises_to_json(tmp_path) -> None:
    doctor = make_doctor(tmp_path)
    report = doctor.run()
    payload = report.to_dict()

    assert payload["ok"] is True
    assert len(payload["checks"]) == 10
    assert json.loads(json.dumps(payload)) == payload
    assert isinstance(report.lines()[0], str)
    doctor.close()


# ---------------------------------------------------------------------------
# security audit
# ---------------------------------------------------------------------------


def two_tenants(tmp_path, fake: FakeRagFlow):
    store = TenantStore(tmp_path)
    alice_dataset = fake.seed_dataset("alice_personal", owner="key-a")
    bob_dataset = fake.seed_dataset("bob_personal", owner="key-b")
    family_dataset = fake.seed_dataset("family_shared", owner="key-b", permission="team")
    store.upsert(
        TenantRecord(
            name="alice",
            nextcloud_username="alice",
            stage="complete",
            personal_dataset_name="alice_personal",
            personal_dataset_id=alice_dataset,
        )
    )
    store.upsert(
        TenantRecord(
            name="bob",
            nextcloud_username="bob",
            stage="complete",
            personal_dataset_name="bob_personal",
            personal_dataset_id=bob_dataset,
            family_dataset_name="family_shared",
            family_dataset_id=family_dataset,
        )
    )
    store.set_secrets(
        {api_key_env("alice"): "key-a", app_password_env("alice"): "APP" + "p" * 60}
    )
    store.set_secrets(
        {api_key_env("bob"): "key-b", app_password_env("bob"): "APP" + "p" * 60}
    )
    return store


def audit_doctor(tmp_path, fake, store, **kwargs) -> StackDoctor:
    return StackDoctor(
        default_config(),
        tmp_path,
        runner=FakeDocker(),
        transport=doctor_transport(),
        store=store,
        client_factory=lambda config, key: fake.client(key),
        audit_timeout=1.0,
        sleep=lambda seconds: None,
        clock=lambda: 0.0,
        **kwargs,
    )


def test_audit_passes_when_isolation_holds(tmp_path) -> None:
    fake = FakeRagFlow()
    store = two_tenants(tmp_path, fake)
    doctor = audit_doctor(tmp_path, fake, store)

    checks = {check.name: check for check in doctor.security_audit()}

    assert checks["audit-tenants"].status == DOCTOR_PASS
    assert checks["audit-b-private-dataset"].status == DOCTOR_PASS
    assert checks["audit-b-family-dataset"].status == DOCTOR_PASS
    assert checks["audit-codeword-planted"].status == DOCTOR_PASS
    assert checks["audit-codeword-isolation"].status == DOCTOR_PASS
    assert checks["audit-cross-tenant-attack"].status == DOCTOR_PASS
    assert checks["audit-cleanup"].status == DOCTOR_PASS
    assert all(check.status == DOCTOR_PASS for check in checks.values())
    doctor.close()


def test_audit_fails_when_cross_tenant_read_leaks(tmp_path) -> None:
    fake = FakeRagFlow(leak_cross_tenant=True)
    store = two_tenants(tmp_path, fake)
    doctor = audit_doctor(tmp_path, fake, store)

    checks = {check.name: check for check in doctor.security_audit()}

    assert checks["audit-cross-tenant-attack"].status == DOCTOR_FAIL
    assert "chunk" in checks["audit-cross-tenant-attack"].detail
    doctor.close()


def test_audit_fails_when_the_codeword_leaks(tmp_path) -> None:
    fake = FakeRagFlow(leak_codeword=True)
    store = two_tenants(tmp_path, fake)
    doctor = audit_doctor(tmp_path, fake, store)

    checks = {check.name: check for check in doctor.security_audit()}

    assert checks["audit-codeword-isolation"].status == DOCTOR_FAIL
    doctor.close()


def test_audit_skips_the_search_when_parsing_fails(tmp_path) -> None:
    fake = FakeRagFlow(document_run="FAIL")
    store = two_tenants(tmp_path, fake)
    doctor = audit_doctor(tmp_path, fake, store)

    checks = {check.name: check for check in doctor.security_audit()}

    assert checks["audit-codeword-planted"].status == DOCTOR_WARN
    assert checks["audit-codeword-isolation"].status == DOCTOR_SKIP
    assert checks["audit-cleanup"].status == DOCTOR_PASS
    doctor.close()


def test_audit_requires_two_provisioned_tenants(tmp_path) -> None:
    fake = FakeRagFlow()
    store = TenantStore(tmp_path)
    store.upsert(
        TenantRecord(name="alice", nextcloud_username="alice", stage="complete", personal_dataset_id="ds-1")
    )
    doctor = audit_doctor(tmp_path, fake, store)

    checks = doctor.security_audit()
    assert len(checks) == 1
    assert checks[0].name == "audit-tenants"
    assert checks[0].status == DOCTOR_FAIL
    doctor.close()


def test_audit_respects_explicit_tenant_names(tmp_path) -> None:
    fake = FakeRagFlow()
    store = two_tenants(tmp_path, fake)
    doctor = audit_doctor(tmp_path, fake, store)

    checks = {check.name: check for check in doctor.security_audit(user_a="alice", user_b="bob")}
    assert checks["audit-tenants"].status == DOCTOR_PASS
    assert "A=alice B=bob" in checks["audit-tenants"].detail
    doctor.close()

    failing = audit_doctor(tmp_path, fake, store)
    checks = failing.security_audit(user_a="ghost")
    assert checks[0].status == DOCTOR_FAIL
    failing.close()


def test_doctor_run_includes_the_audit_checks(tmp_path) -> None:
    fake = FakeRagFlow()
    store = two_tenants(tmp_path, fake)
    doctor = audit_doctor(tmp_path, fake, store)

    report = doctor.run(security_audit=True)

    names = {check.name for check in report.checks}
    assert "audit-cross-tenant-attack" in names
    assert len(report.checks) > 10
    doctor.close()
