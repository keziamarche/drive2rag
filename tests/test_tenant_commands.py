"""Offline tests for 'drive2rag user add/remove' and 'mcp-config'.

The Nextcloud side is a fake adapter, the WebDAV side is a stub and RAGFlow is
an httpx.MockTransport; the tenant state lives in tmp_path.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
import yaml

from drive2rag.config import default_config, parse_env_file, save_config
from drive2rag.tenant.mcp_cmd import (
    CLIENTS,
    McpConfigError,
    build_mcp_snippet,
    credential_placeholder,
    server_name,
)
from drive2rag.tenant.nextcloud_occ import NextcloudOCCError
from drive2rag.tenant.state import (
    TenantRecord,
    TenantStore,
    api_key_env,
    app_password_env,
    login_password_env,
)
from drive2rag.tenant.user_cmd import (
    TenantCommandError,
    add_tenant,
    remove_tenant,
)
from tenant_fakes import FakeOCC, FakeRagFlow, make_webdav_factory

APP_PASSWORD = "APP" + "p" * 60


def write_config(tmp_path: Path):
    config = default_config()
    save_config(config, tmp_path / "drive2rag.yaml")
    return config


def seeded(tmp_path: Path, *, tenant: str = "alice", key: str = "key-alice"):
    store = TenantStore(tmp_path)
    store.set_secrets({api_key_env(tenant): key})
    return store


# ---------------------------------------------------------------------------
# user add
# ---------------------------------------------------------------------------


def test_user_add_provisions_the_whole_chain(tmp_path) -> None:
    config = write_config(tmp_path)
    fake = FakeRagFlow()
    occ = FakeOCC()
    webdav_factory = make_webdav_factory()

    report = add_tenant(
        config,
        tmp_path,
        "alice",
        api_key="key-alice",
        occ=occ,
        client=fake.client("key-alice"),
        webdav_factory=webdav_factory,
    )

    assert report.name == "alice"
    assert report.quota == "10G"
    assert report.personal_dataset_name == "alice_personal"
    assert report.family_dataset_name == "family_shared"
    assert occ.quotas["alice"] == "10G"
    assert occ.groups == {"family"}

    dataset_posts = fake.requests_of("POST", "/api/v1/datasets")
    bodies = [item["body"] for item in dataset_posts]
    assert [body["name"] for body in bodies] == ["alice_personal", "family_shared"]
    assert [body["permission"] for body in bodies] == ["me", "team"]
    for body in bodies:
        parser = body["parser_config"]
        assert parser["auto_keywords"] == 0
        assert parser["auto_questions"] == 0
        assert parser["raptor"] == {"use_raptor": False}
        assert parser["graphrag"] == {"use_graphrag": False}
        assert body["embedding_model"] == "model-1"

    connector_posts = fake.requests_of("POST", "/api/v1/connectors", exact=True)
    configs = [item["body"]["config"] for item in connector_posts]
    assert [item["remote_path"] for item in configs] == ["/Personal", "/FamilyShared"]
    for item in configs:
        assert item["base_url"] == "http://nextcloud/remote.php/dav/files/alice"
        assert item["sync_deleted_files"] is True
        assert item["excluded_paths"] == ["/Pictures/", "/AgentHistory/"]
        assert item["credentials"]["username"] == "alice"
        assert item["credentials"]["password"] == APP_PASSWORD

    assert len(fake.requests_of("POST", "/test")) == 2
    personal_connector = next(
        connector_id
        for connector_id, connector in fake.connectors.items()
        if connector["name"] == "webdav_alice_personal"
    )
    family_connector = next(
        connector_id
        for connector_id, connector in fake.connectors.items()
        if connector["name"] == "webdav_alice_family"
    )
    puts = fake.requests_of("PUT", "/api/v1/datasets")
    assert [item["body"] for item in puts] == [
        {"connectors": [{"id": personal_connector, "auto_parse": True}]},
        {"connectors": [{"id": family_connector, "auto_parse": True}]},
    ]

    record = TenantStore(tmp_path).get("alice")
    assert record is not None and record.complete is True
    personal_id = next(
        dataset_id
        for dataset_id, dataset in fake.datasets.items()
        if dataset["name"] == "alice_personal"
    )
    family_id = next(
        dataset_id
        for dataset_id, dataset in fake.datasets.items()
        if dataset["name"] == "family_shared"
    )
    assert record.personal_dataset_id == personal_id
    assert record.family_dataset_id == family_id
    assert webdav_factory.made[0].created == ["/Personal"]


def test_user_add_stores_secrets_in_env_and_never_prints_them(tmp_path) -> None:
    config = write_config(tmp_path)
    occ = FakeOCC()

    report = add_tenant(
        config,
        tmp_path,
        "alice",
        api_key="key-alice",
        occ=occ,
        client=FakeRagFlow().client("key-alice"),
        webdav_factory=make_webdav_factory(),
    )

    env = parse_env_file(tmp_path / ".env")
    assert env[api_key_env("alice")] == "key-alice"
    assert env[app_password_env("alice")] == APP_PASSWORD
    assert env[login_password_env("alice")] == occ.login_passwords["alice"]
    if os.name == "posix":
        mode = stat.S_IMODE((tmp_path / ".env").stat().st_mode)
        assert mode == 0o600

    rendered = "\n".join(report.lines())
    assert "key-alice" not in rendered
    assert APP_PASSWORD not in rendered
    assert occ.login_passwords["alice"] not in rendered


def test_user_add_without_a_key_explains_the_manual_step(tmp_path) -> None:
    config = write_config(tmp_path)
    occ = FakeOCC()

    with pytest.raises(TenantCommandError) as caught:
        add_tenant(config, tmp_path, "alice", occ=occ, environ={})

    message = str(caught.value)
    assert "no RAGFlow API key" in message
    assert "API Keys" in message
    assert "RAGFLOW_ALICE_API_KEY" in message
    assert "Nothing has been changed yet" in message
    assert occ.calls == []
    assert not (tmp_path / ".drive2rag").exists()


def test_user_add_reads_the_key_from_the_environment(tmp_path) -> None:
    config = write_config(tmp_path)
    report = add_tenant(
        config,
        tmp_path,
        "alice",
        occ=FakeOCC(),
        client=FakeRagFlow().client("env-key"),
        webdav_factory=make_webdav_factory(),
        environ={"RAGFLOW_USER_API_KEY": "env-key"},
    )
    assert report.name == "alice"
    assert parse_env_file(tmp_path / ".env")[api_key_env("alice")] == "env-key"


def test_user_add_rejects_an_invalid_name(tmp_path) -> None:
    config = write_config(tmp_path)
    with pytest.raises(NextcloudOCCError, match="invalid tenant name"):
        add_tenant(config, tmp_path, "Alice!", api_key="key")


def test_user_add_refuses_to_provision_twice(tmp_path) -> None:
    config = write_config(tmp_path)
    fake = FakeRagFlow()
    occ = FakeOCC()
    factory = make_webdav_factory()
    add_tenant(
        config, tmp_path, "alice", api_key="key-alice", occ=occ,
        client=fake.client("key-alice"), webdav_factory=factory,
    )

    with pytest.raises(TenantCommandError, match="already provisioned"):
        add_tenant(
            config, tmp_path, "alice", api_key="key-alice", occ=occ,
            client=fake.client("key-alice"), webdav_factory=factory,
        )


def test_user_add_refuses_to_adopt_a_foreign_nextcloud_account(tmp_path) -> None:
    config = write_config(tmp_path)
    occ = FakeOCC(existing_users=("alice",))

    with pytest.raises(TenantCommandError, match="refusing to adopt"):
        add_tenant(
            config, tmp_path, "alice", api_key="key-alice", occ=occ,
            client=FakeRagFlow().client("key-alice"),
            webdav_factory=make_webdav_factory(),
        )


def test_user_add_resumes_an_incomplete_tenant(tmp_path) -> None:
    config = write_config(tmp_path)
    store = TenantStore(tmp_path)
    store.upsert(
        TenantRecord(
            name="alice",
            nextcloud_username="alice",
            stage="datasets",
            personal_dataset_name="alice_personal",
            personal_dataset_id="ds-seeded",
        )
    )
    store.set_secrets(
        {
            api_key_env("alice"): "key-alice",
            app_password_env("alice"): APP_PASSWORD,
            login_password_env("alice"): "LOGIN" + "x" * 40,
        }
    )
    fake = FakeRagFlow()
    fake.seed_dataset("alice_personal", owner="key-alice", dataset_id="ds-seeded")
    occ = FakeOCC(existing_users=("alice",))

    report = add_tenant(
        config,
        tmp_path,
        "alice",
        occ=occ,
        client=fake.client("key-alice"),
        webdav_factory=make_webdav_factory(),
    )

    assert report.personal_dataset_id == "ds-seeded"
    assert occ.created_users() == []
    assert len(fake.requests_of("POST", "/api/v1/datasets")) == 1


def test_user_add_warns_when_the_family_share_is_invisible(tmp_path) -> None:
    config = write_config(tmp_path)
    report = add_tenant(
        config,
        tmp_path,
        "alice",
        api_key="key-alice",
        occ=FakeOCC(),
        client=FakeRagFlow().client("key-alice"),
        webdav_factory=make_webdav_factory(family_visible=False),
    )

    assert any("/FamilyShared" in warning for warning in report.warnings)


def test_user_add_can_skip_the_family_dataset(tmp_path) -> None:
    config = write_config(tmp_path)
    fake = FakeRagFlow()
    report = add_tenant(
        config,
        tmp_path,
        "alice",
        api_key="key-alice",
        family_dataset=False,
        occ=FakeOCC(),
        client=fake.client("key-alice"),
        webdav_factory=make_webdav_factory(),
    )

    assert report.family_dataset_id == ""
    assert len(fake.requests_of("POST", "/api/v1/datasets", exact=True)) == 1
    assert len(fake.requests_of("POST", "/api/v1/connectors", exact=True)) == 1


def test_user_add_reports_a_failing_webdav_test(tmp_path) -> None:
    config = write_config(tmp_path)
    fake = FakeRagFlow(webdav_test_ok=False)

    with pytest.raises(Exception) as caught:
        add_tenant(
            config,
            tmp_path,
            "alice",
            api_key="key-alice",
            occ=FakeOCC(),
            client=fake.client("key-alice"),
            webdav_factory=make_webdav_factory(),
        )
    assert "WebDAV" in str(caught.value) or "cannot connect" in str(caught.value)


def test_user_add_waits_for_the_first_sync_when_asked(tmp_path) -> None:
    config = write_config(tmp_path)
    fake = FakeRagFlow()
    report = add_tenant(
        config,
        tmp_path,
        "alice",
        api_key="key-alice",
        occ=FakeOCC(),
        client=fake.client("key-alice"),
        webdav_factory=make_webdav_factory(),
        sync_wait=5.0,
        sleep=lambda seconds: None,
    )
    assert report.name == "alice"
    assert any("logs" in item["path"] for item in fake.requests)


# ---------------------------------------------------------------------------
# user remove
# ---------------------------------------------------------------------------


def provision(tmp_path: Path):
    config = write_config(tmp_path)
    fake = FakeRagFlow()
    occ = FakeOCC()
    add_tenant(
        config, tmp_path, "alice", api_key="key-alice", occ=occ,
        client=fake.client("key-alice"), webdav_factory=make_webdav_factory(),
    )
    return config, fake, occ


def test_user_remove_disables_the_account_and_keeps_the_data(tmp_path) -> None:
    config, fake, occ = provision(tmp_path)

    expected_connectors = tuple(fake.connectors)
    report = remove_tenant(
        config, tmp_path, "alice", occ=occ, client=fake.client("key-alice")
    )

    assert report.nextcloud_action == "disabled"
    assert occ.disabled == {"alice"}
    assert occ.deleted == set()
    assert set(report.connectors_removed) == set(expected_connectors)
    assert fake.connectors == {}
    assert len(fake.datasets) == 2
    store = TenantStore(tmp_path)
    assert store.get("alice") is None
    env_path = tmp_path / ".env"
    env = parse_env_file(env_path) if env_path.exists() else {}
    assert api_key_env("alice") not in env


def test_user_remove_purge_deletes_the_account_and_private_dataset(tmp_path) -> None:
    config, fake, occ = provision(tmp_path)
    personal_id = next(
        dataset_id
        for dataset_id, dataset in fake.datasets.items()
        if dataset["name"] == "alice_personal"
    )
    family_id = next(
        dataset_id
        for dataset_id, dataset in fake.datasets.items()
        if dataset["name"] == "family_shared"
    )

    report = remove_tenant(
        config,
        tmp_path,
        "alice",
        purge_data=True,
        confirm=lambda question: True,
        occ=occ,
        client=fake.client("key-alice"),
    )

    assert report.purged is True
    assert occ.deleted == {"alice"}
    assert report.datasets_removed == (personal_id,)
    assert personal_id not in fake.datasets
    assert family_id in fake.datasets  # the shared family dataset survives
    assert any("kept" in warning for warning in report.warnings)


def test_user_remove_purge_asks_for_confirmation(tmp_path) -> None:
    config, fake, occ = provision(tmp_path)

    with pytest.raises(TenantCommandError, match="cancelled"):
        remove_tenant(
            config,
            tmp_path,
            "alice",
            purge_data=True,
            confirm=lambda question: False,
            occ=occ,
            client=fake.client("key-alice"),
        )

    assert occ.deleted == set()
    assert TenantStore(tmp_path).get("alice") is not None


def test_user_remove_unknown_tenant_is_a_clear_error(tmp_path) -> None:
    config = write_config(tmp_path)
    with pytest.raises(TenantCommandError, match="unknown tenant"):
        remove_tenant(config, tmp_path, "ghost", occ=FakeOCC())


def test_user_remove_without_a_key_still_disables_the_account(tmp_path) -> None:
    config, fake, occ = provision(tmp_path)
    TenantStore(tmp_path).forget_tenant("alice")

    report = remove_tenant(config, tmp_path, "alice", occ=occ, environ={})

    assert occ.disabled == {"alice"}
    assert any("no RAGFlow API key" in warning for warning in report.warnings)
    assert TenantStore(tmp_path).get("alice") is None


# ---------------------------------------------------------------------------
# mcp-config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("client", ["antigravity", "claude", "cursor", "generic"])
def test_mcp_config_json_clients_use_the_safe_placeholder(tmp_path, client) -> None:
    config = write_config(tmp_path)
    store = seeded(tmp_path, key="key-alice")

    snippet = build_mcp_snippet(config, "alice", client=client, store=store)
    document = json.loads(snippet.text)
    server = document["mcpServers"][server_name("alice")]

    assert server_name("alice") == "ragflow-alice"
    assert "key-alice" not in snippet.text
    assert "${RAGFLOW_API_KEY}" in snippet.text
    assert "Bearer ${RAGFLOW_API_KEY}" == server["headers"]["Authorization"]
    assert config.endpoints.ragflow_mcp_url in snippet.text


def test_mcp_config_dsh_renders_yaml_with_a_credential_template(tmp_path) -> None:
    config = write_config(tmp_path)
    store = seeded(tmp_path, key="key-alice")

    snippet = build_mcp_snippet(config, "alice", client="dsh", store=store)
    document = yaml.safe_load(snippet.text)
    block = document[0]["insert"][0]

    assert block["id"] == "mcp-ragflow-alice"
    assert block["name"] == "@deepseek-ai/dsh-mcp-client"
    assert block["config"]["transport"] == "streamable-http"
    assert block["config"]["headers"]["Authorization"] == (
        "Bearer " + credential_placeholder("alice")
    )
    assert "${credential:RAGFLOW_ALICE_API_KEY}" in snippet.text
    assert "key-alice" not in snippet.text


def test_mcp_config_inline_token_only_when_explicitly_requested(tmp_path) -> None:
    config = write_config(tmp_path)
    store = seeded(tmp_path, key="key-alice")

    snippet = build_mcp_snippet(
        config, "alice", client="generic", inline_token=True, store=store
    )

    assert "Bearer key-alice" in snippet.text
    assert "${RAGFLOW_API_KEY}" not in snippet.text


def test_mcp_config_inline_requires_a_token(tmp_path) -> None:
    config = write_config(tmp_path)
    with pytest.raises(McpConfigError, match="no RAGFlow API key"):
        build_mcp_snippet(
            config, "alice", inline_token=True, store=TenantStore(tmp_path), environ={}
        )


def test_mcp_config_rejects_an_unknown_client(tmp_path) -> None:
    config = write_config(tmp_path)
    with pytest.raises(McpConfigError, match="unknown client") as caught:
        build_mcp_snippet(config, "alice", client="notepad")
    assert "antigravity" in str(caught.value)
    assert set(CLIENTS) == {"antigravity", "claude", "cursor", "dsh", "generic"}
