"""Offline tests for the Nextcloud occ adapter and the WebDAV helper."""

from __future__ import annotations

import json

import httpx
import pytest

from drive2rag.tenant.nextcloud_occ import (
    APP_PASSWORD_NAME,
    CommandResult,
    NextcloudOCCAdapter,
    NextcloudOCCError,
    NextcloudWebDAVClient,
    _redact_text,
    validate_nextcloud_uid,
)

APP_TOKEN = "Z" * 64
LOGIN_PASSWORD = "L" * 48


class RecordingRunner:
    """Command runner that records argv/env and delegates to a responder."""

    def __init__(self, responder=None) -> None:
        self.calls: list[dict] = []
        self._responder = responder

    def run(self, argv, *, check=True, timeout=None, input_text=None, env=None):
        args = [str(item) for item in argv]
        self.calls.append({"argv": args, "env": dict(env or {}), "input": input_text})
        if self._responder is not None:
            return self._responder(args, dict(env or {}))
        return CommandResult(tuple(args), 0, "", "")


def make_adapter(responder=None, *, password: str = LOGIN_PASSWORD):
    runner = RecordingRunner(responder)
    adapter = NextcloudOCCAdapter(
        runner=runner, password_factory=lambda: password
    )
    return adapter, runner


def test_occ_argv_carries_env_names_never_values() -> None:
    adapter, _ = make_adapter()
    argv = adapter.occ_argv("user:add", "alice", env={"NC_PASS": LOGIN_PASSWORD})

    assert argv[0:2] == ["docker", "exec"]
    assert ["-e", "NC_PASS"] == argv[2:4]
    assert "-u" in argv and "www-data" in argv
    assert "alice" in argv
    assert LOGIN_PASSWORD not in argv


def test_create_user_passes_password_through_the_environment_only() -> None:
    def responder(argv, env):
        if "user:add" in argv:
            return CommandResult(tuple(argv), 0, "created", "")
        if "user:list" in argv:
            return CommandResult(tuple(argv), 0, json.dumps({"alice": ["alice", True]}), "")
        return CommandResult(tuple(argv), 0, "", "")

    adapter, runner = make_adapter(responder)
    created = adapter.create_user("alice", display_name="Alice", email="a@example.com")

    assert created.uid == "alice"
    assert created.password == LOGIN_PASSWORD
    assert created.display_name == "Alice"
    add_call = next(call for call in runner.calls if "user:add" in call["argv"])
    assert add_call["env"]["NC_PASS"] == LOGIN_PASSWORD
    assert add_call["env"]["OC_PASS"] == LOGIN_PASSWORD
    assert LOGIN_PASSWORD not in " ".join(add_call["argv"])
    assert "--display-name" in add_call["argv"]
    assert "--group" in add_call["argv"]
    assert "a@example.com" in add_call["argv"]


def test_create_user_verifies_the_account_exists() -> None:
    def responder(argv, env):
        if "user:add" in argv:
            return CommandResult(tuple(argv), 0, "", "")
        return CommandResult(tuple(argv), 0, json.dumps({}), "")

    adapter, _ = make_adapter(responder)
    with pytest.raises(NextcloudOCCError, match="missing from user:list"):
        adapter.create_user("alice")


def test_list_users_accepts_object_and_list_shapes() -> None:
    shapes = [json.dumps({"alice": None, "bob": ["Bob", True]}), json.dumps(["alice", "bob"])]
    for shape in shapes:
        adapter, _ = make_adapter(
            lambda argv, env, body=shape: CommandResult(tuple(argv), 0, body, "")
        )
        assert adapter.user_exists("alice") is True
        assert adapter.user_exists("carol") is False


def test_set_quota_writes_and_reads_back() -> None:
    def responder(argv, env):
        if "user:setting" in argv and len(argv) >= 7:
            return CommandResult(tuple(argv), 0, "10G\n", "")
        return CommandResult(tuple(argv), 0, "", "")

    adapter, runner = make_adapter(responder)
    assert adapter.set_quota("alice", "10G") == "10G"
    assert adapter.get_quota("alice") == "10G"
    assert any("user:setting" in call["argv"] for call in runner.calls)


def test_set_quota_mismatch_is_an_error() -> None:
    adapter, _ = make_adapter(
        lambda argv, env: CommandResult(tuple(argv), 0, "5G\n", "")
    )
    with pytest.raises(NextcloudOCCError, match="read-back mismatch"):
        adapter.set_quota("alice", "10G")


@pytest.mark.parametrize("quota", ["ten gigs", "10 GB!", "-1G", ""])
def test_set_quota_rejects_invalid_values(quota) -> None:
    adapter, _ = make_adapter()
    with pytest.raises(NextcloudOCCError, match="invalid quota"):
        adapter.set_quota("alice", quota)


def test_create_app_password_parses_the_last_token_line() -> None:
    output = "Created new app password: " + APP_TOKEN + "\n"
    adapter, runner = make_adapter(
        lambda argv, env: CommandResult(tuple(argv), 0, output, "")
    )
    token = adapter.create_app_password("alice", LOGIN_PASSWORD)

    assert token == APP_TOKEN
    call = runner.calls[-1]
    assert "user:auth-tokens:add" in call["argv"]
    assert "--name=" + APP_PASSWORD_NAME in call["argv"]
    assert call["env"]["NC_PASS"] == LOGIN_PASSWORD
    assert LOGIN_PASSWORD not in " ".join(call["argv"])


def test_create_app_password_accepts_a_bare_token_line() -> None:
    adapter, _ = make_adapter(
        lambda argv, env: CommandResult(tuple(argv), 0, APP_TOKEN + "\n", "")
    )
    assert adapter.create_app_password("alice", LOGIN_PASSWORD) == APP_TOKEN


def test_create_app_password_fails_cleanly_on_unusable_output() -> None:
    adapter, _ = make_adapter(
        lambda argv, env: CommandResult(tuple(argv), 0, "no token in here\n", "")
    )
    with pytest.raises(NextcloudOCCError) as caught:
        adapter.create_app_password("alice", LOGIN_PASSWORD)
    assert "did not return a usable app password" in str(caught.value)


def test_ensure_group_treats_existing_group_as_success() -> None:
    def responder(argv, env):
        if "group:add" in argv:
            return CommandResult(tuple(argv), 1, "", "group already exists")
        return CommandResult(tuple(argv), 0, json.dumps({"family": []}), "")

    adapter, _ = make_adapter(responder)
    assert adapter.ensure_group("family") is True


def test_ensure_group_raises_when_it_cannot_be_created() -> None:
    adapter, _ = make_adapter(
        lambda argv, env: CommandResult(tuple(argv), 1, "", "permission denied")
    )
    with pytest.raises(NextcloudOCCError, match="cannot create Nextcloud group"):
        adapter.ensure_group("family")


def test_disable_and_delete_user() -> None:
    adapter, runner = make_adapter()
    assert adapter.disable_user("alice") is True
    assert adapter.delete_user("alice") is True
    commands = [" ".join(call["argv"]) for call in runner.calls]
    assert any("user:disable alice" in item for item in commands)
    assert any("user:delete alice" in item for item in commands)


def test_delete_user_tolerates_an_already_absent_account() -> None:
    def responder(argv, env):
        if "user:delete" in argv:
            return CommandResult(tuple(argv), 1, "", "user does not exist")
        return CommandResult(tuple(argv), 0, json.dumps({}), "")

    adapter, _ = make_adapter(responder)
    assert adapter.delete_user("ghost") is True


@pytest.mark.parametrize("name", ["alice", "a-b_c", "m1", "abc"])
def test_valid_tenant_names(name) -> None:
    assert validate_nextcloud_uid(name) == name


@pytest.mark.parametrize(
    "name", ["Alice!", "a", "1alice", "-alice", "alice space", "", "a" * 40]
)
def test_invalid_tenant_names(name) -> None:
    with pytest.raises(NextcloudOCCError, match="invalid tenant name"):
        validate_nextcloud_uid(name)


def test_redaction_hides_long_tokens() -> None:
    text = "failed with token " + "A" * 64
    assert "A" * 64 not in _redact_text(text)
    assert "<redacted>" in _redact_text(text)


def _webdav(handler, *, password: str = "app-password"):
    transport = httpx.MockTransport(handler)
    return NextcloudWebDAVClient(
        "http://nextcloud.invalid/remote.php/dav/files/alice",
        username="alice",
        password=password,
        transport=transport,
    )


def test_webdav_propfind_returns_207_for_existing_folder() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(207, content=b"<xml/>")

    client = _webdav(handler)
    response = client.propfind("/Personal")

    assert response.status_code == 207
    assert client.exists("/Personal") is True
    assert seen[0].method == "PROPFIND"
    assert seen[0].headers["Depth"] == "0"
    assert seen[0].url.path.endswith("/alice/Personal")


def test_webdav_mkcol_is_idempotent() -> None:
    statuses = iter([201, 405])
    client = _webdav(lambda request: httpx.Response(next(statuses)))
    assert client.ensure_directory("/Personal") is True
    assert client.ensure_directory("/Personal") is True


def test_webdav_mkcol_missing_parent_is_reported() -> None:
    client = _webdav(lambda request: httpx.Response(409))
    with pytest.raises(NextcloudOCCError, match="parent collection is missing"):
        client.ensure_directory("/Personal")


def test_webdav_transport_error_never_echoes_the_password() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    client = _webdav(handler, password="super-secret-app-password")
    with pytest.raises(NextcloudOCCError) as caught:
        client.propfind("/")
    assert "super-secret-app-password" not in str(caught.value)
    assert "not reachable" in str(caught.value)
