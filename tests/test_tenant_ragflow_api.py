"""Offline tests for the RAGFlow /api/v1 client.

Every request is served by httpx.MockTransport, so these tests pin the exact
JSON shape sent to RAGFlow v0.27.3: dataset parser switches, WebDAV connector
config and units, retrieval body and the error envelope.
"""

from __future__ import annotations

import json

import httpx
import pytest

from drive2rag.tenant.ragflow_api import (
    CHAT_LLM_PARSER_DEFAULTS,
    Connector,
    RAGFlowAuthError,
    RAGFlowClient,
    RAGFlowError,
    RetrievalHit,
    disabled_chat_llm_parser_config,
)

BASE = "http://ragflow.invalid"
API_KEY = "test-key"


def make_client(handler, *, key: str = API_KEY):
    return RAGFlowClient(BASE, key, transport=httpx.MockTransport(handler))


def ok(data):
    return httpx.Response(200, json={"code": 0, "message": "success", "data": data})


def envelope(code, message):
    return httpx.Response(200, json={"code": code, "message": message, "data": None})


def test_parser_config_disables_all_four_chat_llm_features() -> None:
    config = disabled_chat_llm_parser_config()

    assert config["auto_keywords"] == 0
    assert config["auto_questions"] == 0
    assert config["raptor"] == {"use_raptor": False}
    assert config["graphrag"] == {"use_graphrag": False}
    assert config["chunk_token_num"] == 512
    assert CHAT_LLM_PARSER_DEFAULTS["auto_keywords"] == 0
    # A second call must not hand out a shared mutable dict.
    config["raptor"]["use_raptor"] = True
    assert disabled_chat_llm_parser_config()["raptor"]["use_raptor"] is False


def test_create_dataset_sends_the_exact_contract() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return ok(
            {
                "id": "ds-1",
                "name": "alice_personal",
                "permission": "me",
                "chunk_method": "naive",
                "embedding_model": "model-1",
                "document_count": 0,
                "chunk_count": 0,
            }
        )

    client = make_client(handler)
    dataset = client.create_dataset(
        "alice_personal", embedding_model="model-1"
    )

    body = json.loads(captured[0].content)
    assert captured[0].method == "POST"
    assert captured[0].url.path == "/api/v1/datasets"
    assert captured[0].headers["authorization"] == "Bearer " + API_KEY
    assert body["name"] == "alice_personal"
    assert body["permission"] == "me"
    assert body["chunk_method"] == "naive"
    assert body["parser_config"]["auto_keywords"] == 0
    assert body["parser_config"]["auto_questions"] == 0
    assert body["parser_config"]["raptor"]["use_raptor"] is False
    assert body["parser_config"]["graphrag"]["use_graphrag"] is False
    assert dataset.id == "ds-1"
    assert dataset.permission == "me"


def test_create_dataset_rejects_bad_permission() -> None:
    client = make_client(lambda request: ok({}))
    with pytest.raises(RAGFlowError, match="permission"):
        client.create_dataset("x", permission="public")


def test_list_and_find_datasets_filter_by_name() -> None:
    payload = [
        {"id": "ds-1", "name": "alice_personal", "permission": "me"},
        {"id": "ds-2", "name": "family_shared", "permission": "team"},
    ]
    client = make_client(lambda request: ok(payload))

    everything = client.list_datasets()
    assert len(everything) == 2
    assert client.find_dataset("family_shared").id == "ds-2"
    assert client.find_dataset("missing") is None


def test_delete_datasets_sends_ids() -> None:
    captured = []

    def handler(request):
        captured.append(request)
        return ok(True)

    client = make_client(handler)
    client.delete_datasets(["ds-1", "ds-2"])

    assert captured[0].method == "DELETE"
    assert json.loads(captured[0].content) == {"ids": ["ds-1", "ds-2"]}


def test_update_dataset_connectors_replaces_the_binding_set() -> None:
    captured = []

    def handler(request):
        captured.append(request)
        return ok({"id": "ds-1", "connectors": []})

    client = make_client(handler)
    client.bind_connector("ds-1", "conn-9")

    body = json.loads(captured[0].content)
    assert captured[0].method == "PUT"
    assert captured[0].url.path == "/api/v1/datasets/ds-1"
    assert body == {"connectors": [{"id": "conn-9", "auto_parse": True}]}


def test_webdav_connector_config_is_complete_and_normalised() -> None:
    config = RAGFlowClient.webdav_connector_config(
        base_url="http://nextcloud/remote.php/dav/files/alice/",
        username="alice",
        password="app-password",
        remote_path="Personal",
        excluded_paths=["/Pictures/", "/AgentHistory/"],
    )

    assert config["base_url"] == "http://nextcloud/remote.php/dav/files/alice"
    assert config["remote_path"] == "/Personal"
    assert config["credentials"] == {"username": "alice", "password": "app-password"}
    assert config["sync_deleted_files"] is True
    assert config["allow_images"] is False
    assert config["batch_size"] == 2
    assert config["excluded_paths"] == ["/Pictures/", "/AgentHistory/"]


@pytest.mark.parametrize("bad", ["Pictures", "relative/path"])
def test_webdav_connector_config_rejects_relative_exclusions(bad) -> None:
    with pytest.raises(RAGFlowError, match="excluded_paths"):
        RAGFlowClient.webdav_connector_config(
            base_url="http://nextcloud/remote.php/dav/files/alice",
            username="alice",
            password="app-password",
            excluded_paths=[bad],
        )


def test_create_webdav_connector_sends_documented_units_and_flags() -> None:
    captured = []

    def handler(request):
        captured.append(request)
        return ok(
            {
                "id": "conn-1",
                "name": "webdav_alice_personal",
                "source": "webdav",
                "status": "0",
                "refresh_freq": 15,
                "prune_freq": 1440,
                "config": {
                    "base_url": "http://nextcloud/remote.php/dav/files/alice",
                    "credentials": {"username": "alice", "password": "app-password"},
                },
            }
        )

    client = make_client(handler)
    connector = client.create_webdav_connector(
        "webdav_alice_personal",
        base_url="http://nextcloud/remote.php/dav/files/alice",
        username="alice",
        password="app-password",
        remote_path="/Personal",
        excluded_paths=["/Pictures/", "/AgentHistory/"],
    )

    body = json.loads(captured[0].content)
    assert body["source"] == "webdav"
    assert body["refresh_freq"] == 15
    assert body["prune_freq"] == 1440
    assert body["timeout_secs"] == 1740
    assert body["config"]["remote_path"] == "/Personal"
    assert body["config"]["sync_deleted_files"] is True
    assert body["config"]["excluded_paths"] == ["/Pictures/", "/AgentHistory/"]

    # The response echoes the WebDAV password; the returned object must not.
    assert "app-password" not in json.dumps(
        {
            "id": connector.id,
            "name": connector.name,
            "source": connector.source,
            "status": connector.status,
        }
    )
    assert "app-password" not in repr(connector)


def test_test_webdav_connector_reports_success_and_failure() -> None:
    def success(request):
        assert request.url.path == "/api/v1/connectors/webdav/test"
        body = json.loads(request.content)
        assert body["source"] == "webdav"
        assert body["config"]["credentials"]["username"] == "alice"
        return ok(True)

    client = make_client(success)
    assert (
        client.test_webdav_connector(
            base_url="http://nextcloud/remote.php/dav/files/alice",
            username="alice",
            password="app-password",
        )
        is True
    )

    failing = make_client(lambda request: ok(False))
    assert (
        failing.test_webdav_connector(
            base_url="http://nextcloud/remote.php/dav/files/alice",
            username="alice",
            password="app-password",
        )
        is False
    )


def test_delete_connector_hits_the_connector_route() -> None:
    captured = []

    def handler(request):
        captured.append(request)
        return ok(True)

    make_client(handler).delete_connector("conn-1")
    assert captured[0].method == "DELETE"
    assert captured[0].url.path == "/api/v1/connectors/conn-1"


def test_connector_logs_are_parsed() -> None:
    payload = {
        "total": 2,
        "logs": [
            {"status": "3", "task_type": "sync", "new_docs_indexed": 4},
            {"status": "4", "task_type": "prune", "error_msg": "Task timeout"},
        ],
    }
    client = make_client(lambda request: ok(payload))
    rows = client.connector_logs("conn-1")

    assert rows[0].done is True
    assert rows[0].new_docs_indexed == 4
    assert rows[1].failed is True
    assert rows[1].error_msg == "Task timeout"


def test_wait_for_sync_polls_until_done() -> None:
    responses = iter(
        [
            ok({"logs": [{"status": "1", "task_type": "sync"}]}),
            ok({"logs": [{"status": "3", "task_type": "sync", "new_docs_indexed": 2}]}),
        ]
    )
    client = make_client(lambda request: next(responses))
    clock = iter([0.0, 1.0, 2.0, 3.0])

    latest = client.wait_for_sync(
        "conn-1", timeout=60, sleep=lambda seconds: None, clock=lambda: next(clock)
    )

    assert latest is not None and latest.done is True
    assert latest.new_docs_indexed == 2


def test_retrieve_sends_the_contract_and_parses_hits() -> None:
    captured = []

    def handler(request):
        captured.append(request)
        return ok(
            {
                "total": 1,
                "chunks": [
                    {
                        "content": "hello world",
                        "similarity": 0.83,
                        "dataset_id": "ds-1",
                        "document_keyword": "note.txt",
                    }
                ],
            }
        )

    client = make_client(handler)
    result = client.retrieve(
        "hello", ["ds-1"], page_size=3, rerank_id="model-2", highlight=True
    )

    body = json.loads(captured[0].content)
    assert body["question"] == "hello"
    assert body["dataset_ids"] == ["ds-1"]
    assert body["page"] == 1
    assert body["page_size"] == 3
    assert body["similarity_threshold"] == 0.2
    assert body["vector_similarity_weight"] == 0.3
    assert body["rerank_id"] == "model-2"
    assert body["highlight"] is True
    assert result.total == 1
    assert isinstance(result.hits[0], RetrievalHit)
    assert result.contains("hello") is True
    assert result.contains("absent") is False


def test_retrieve_requires_a_question_and_a_dataset() -> None:
    client = make_client(lambda request: ok({"total": 0, "chunks": []}))
    with pytest.raises(RAGFlowError, match="question"):
        client.retrieve("  ", ["ds-1"])
    with pytest.raises(RAGFlowError, match="dataset"):
        client.retrieve("hello", [])


def test_business_error_envelope_becomes_ragflow_error() -> None:
    client = make_client(lambda request: envelope(102, "you don't own the dataset"))
    with pytest.raises(RAGFlowError) as caught:
        client.retrieve("hello", ["ds-other"])
    assert caught.value.code == 102
    assert "own the dataset" in caught.value.message


def test_http_401_becomes_auth_error() -> None:
    client = make_client(lambda request: httpx.Response(401, json={"code": 401}))
    with pytest.raises(RAGFlowAuthError):
        client.version()


def test_permission_code_becomes_permission_error() -> None:
    client = make_client(lambda request: envelope(108, "permission denied"))
    with pytest.raises(RAGFlowError) as caught:
        client.delete_connector("conn-1")
    assert caught.value.code == 108


def test_client_requires_a_key_and_hides_it_in_repr() -> None:
    with pytest.raises(RAGFlowAuthError):
        RAGFlowClient(BASE, "   ")
    client = make_client(lambda request: ok("v0.27.3"))
    assert API_KEY not in repr(client)


def test_probe_reports_reachable_and_unreachable() -> None:
    good = make_client(lambda request: ok("v0.27.3"))
    assert good.probe().ok is True
    assert "v0.27.3" in good.probe().detail

    def broken(request):
        raise httpx.ConnectError("no route", request=request)

    bad = make_client(broken)
    probe = bad.probe()
    assert probe.ok is False
    assert "not reachable" in probe.detail


def test_models_are_listed_and_resolved() -> None:
    client = make_client(
        lambda request: ok(
            [{"model_id": "model-1", "name": "BAAI/bge-m3", "type": "embedding"}]
        )
    )
    refs = client.list_models("embedding")

    assert refs[0].model_id == "model-1"
    assert client.resolve_model_id("BAAI/bge-m3") == "model-1"
    assert client.resolve_model_id("other/model") is None
    assert (
        RAGFlowClient.embedding_model_ref("BAAI/bge-m3")
        == "BAAI/bge-m3@tei-embed@HuggingFace"
    )


def test_document_lifecycle_calls() -> None:
    captured = []

    def handler(request):
        captured.append(request)
        path = request.url.path
        if path.endswith("/documents/parse"):
            return ok({"success_count": 1})
        if request.method == "POST":
            return ok([{"id": "doc-1", "name": "probe.txt", "run": "UNSTART"}])
        if request.method == "GET":
            return ok({"total": 1, "docs": [{"id": "doc-1", "run": "DONE"}]})
        return ok(True)

    client = make_client(handler)
    document = client.upload_text_document("ds-1", "probe.txt", "codeword")
    assert document.id == "doc-1"
    assert captured[0].url.params.get("type") == "local"
    assert b'filename="probe.txt"' in captured[0].content

    client.parse_documents("ds-1", ["doc-1"])
    parse_body = json.loads(captured[1].content)
    assert parse_body == {"document_ids": ["doc-1"]}

    docs = client.wait_for_documents(
        "ds-1", ["doc-1"], timeout=5, sleep=lambda seconds: None, clock=lambda: 0.0
    )
    assert docs[0].done is True

    client.delete_documents("ds-1", ["doc-1"])
    assert json.loads(captured[-1].content) == {"ids": ["doc-1"]}


def test_module_never_imports_a_database_driver() -> None:
    import inspect

    from drive2rag.tenant import ragflow_api

    source = inspect.getsource(ragflow_api)
    for forbidden in (
        "pymysql",
        "mysql.connector",
        "sqlalchemy",
        "import mysql",
        "MYSQL_PASSWORD",
        "create_engine",
    ):
        assert forbidden not in source
