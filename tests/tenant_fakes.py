"""Shared offline fakes for the Part 2 (tenant) test suites.

Nothing here talks to Docker, Nextcloud or RAGFlow: the command runner is a
Python object, the HTTP layer is an httpx.MockTransport and the WebDAV client is
a three-method stub. That keeps the whole tenant suite hermetic on CI.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

import httpx

from drive2rag.tenant.nextcloud_occ import CommandResult, CreatedUser
from drive2rag.tenant.ragflow_api import RAGFlowClient

#: Container set rendered by Part 1; duplicated here on purpose so a template
#: rename in Part 1 fails a Part 2 test instead of silently drifting.
EXPECTED_CONTAINERS = (
    "nextcloud",
    "nextcloud-db",
    "nextcloud-redis",
    "nextcloud-cron",
    "ragflow",
    "ragflow-mysql",
    "ragflow-redis",
    "ragflow-es01",
    "ragflow-minio",
    "ragflow-tei-embed",
    "ragflow-tei-rerank",
)


class FakeOCC:
    """Stand-in for NextcloudOCCAdapter recording every call."""

    def __init__(self, *, existing_users: tuple[str, ...] = ()) -> None:
        self.users = set(existing_users)
        self.groups: set[str] = set()
        self.quotas: dict[str, str] = {}
        self.login_passwords: dict[str, str] = {}
        self.app_passwords: dict[str, str] = {}
        self.disabled: set[str] = set()
        self.deleted: set[str] = set()
        self.calls: list[tuple[Any, ...]] = []
        self.fail_create = False

    def ensure_group(self, group: str = "family") -> bool:
        self.calls.append(("ensure_group", group))
        self.groups.add(group)
        return True

    def user_exists(self, uid: str) -> bool:
        return uid in self.users

    def create_user(
        self,
        uid: str,
        *,
        display_name: str | None = None,
        groups: tuple[str, ...] = ("family",),
        email: str | None = None,
        password: str | None = None,
    ) -> CreatedUser:
        self.calls.append(("create_user", uid))
        if self.fail_create:
            raise RuntimeError("occ user:add failed")
        login = password if password is not None else "LOGIN" + "x" * 40
        self.users.add(uid)
        self.login_passwords[uid] = login
        return CreatedUser(uid=uid, password=login, display_name=display_name or uid)

    def set_quota(self, uid: str, quota: str) -> str:
        self.calls.append(("set_quota", uid, quota))
        self.quotas[uid] = quota
        return quota

    def create_app_password(
        self, uid: str, login_password: str, *, name: str = "drive2rag-webdav"
    ) -> str:
        self.calls.append(("create_app_password", uid))
        token = "APP" + "p" * 60
        self.app_passwords[uid] = token
        return token

    def disable_user(self, uid: str) -> bool:
        self.calls.append(("disable_user", uid))
        self.disabled.add(uid)
        return True

    def delete_user(self, uid: str) -> bool:
        self.calls.append(("delete_user", uid))
        self.deleted.add(uid)
        self.users.discard(uid)
        return True

    def created_users(self) -> list[str]:
        return [call[1] for call in self.calls if call[0] == "create_user"]


class FakeWebDAV:
    """Three-method WebDAV stub used by user add/remove tests."""

    def __init__(self, *, family_visible: bool = True) -> None:
        self.family_visible = family_visible
        self.created: list[str] = []
        self.closed = False

    def ensure_directory(self, path: str) -> bool:
        self.created.append(path)
        return True

    def exists(self, path: str) -> bool:
        if path == "/FamilyShared":
            return self.family_visible
        return False

    def close(self) -> None:
        self.closed = True


def make_webdav_factory(*, family_visible: bool = True) -> Callable[..., FakeWebDAV]:
    """Return a factory plus the list of clients it produced."""
    made: list[FakeWebDAV] = []

    def factory(config: Any, uid: str, password: str) -> FakeWebDAV:
        client = FakeWebDAV(family_visible=family_visible)
        made.append(client)
        return client

    factory.made = made  # type: ignore[attr-defined]
    return factory


class FakeRagFlow:
    """Tiny stateful RAGFlow HTTP server wired into an httpx.MockTransport."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-m3",
        model_id: str = "model-1",
        webdav_test_ok: bool = True,
        leak_cross_tenant: bool = False,
        leak_codeword: bool = False,
        document_run: str = "DONE",
    ) -> None:
        self.datasets: dict[str, dict[str, Any]] = {}
        self.connectors: dict[str, dict[str, Any]] = {}
        self.documents: dict[str, list[dict[str, Any]]] = {}
        self.requests: list[dict[str, Any]] = []
        self.model_name = model_name
        self.model_id = model_id
        self.webdav_test_ok = webdav_test_ok
        self.leak_cross_tenant = leak_cross_tenant
        self.leak_codeword = leak_codeword
        self.document_run = document_run
        self._counter = 0

    # -- helpers ------------------------------------------------------------

    def _next(self, prefix: str) -> str:
        self._counter += 1
        return prefix + "-" + str(self._counter)

    def client(self, api_key: str) -> RAGFlowClient:
        """Return a RAGFlowClient routed through this fake."""
        return RAGFlowClient(
            "http://ragflow.invalid",
            api_key,
            transport=httpx.MockTransport(self.handle),
        )

    def seed_dataset(
        self,
        name: str,
        *,
        owner: str,
        permission: str = "me",
        dataset_id: str | None = None,
    ) -> str:
        identifier = dataset_id or self._next("ds")
        self.datasets[identifier] = {
            "id": identifier,
            "name": name,
            "permission": permission,
            "chunk_method": "naive",
            "embedding_model": self.model_id,
            "owner": owner,
            "connectors": [],
        }
        return identifier

    def seed_connector(self, name: str, *, owner: str, connector_id: str | None = None) -> str:
        identifier = connector_id or self._next("conn")
        self.connectors[identifier] = {
            "id": identifier,
            "name": name,
            "source": "webdav",
            "status": "0",
            "owner": owner,
            "config": {},
        }
        return identifier

    def requests_of(
        self, method: str, path_fragment: str, *, exact: bool = False
    ) -> list[dict[str, Any]]:
        return [
            item
            for item in self.requests
            if item["method"] == method
            and (
                item["path"] == path_fragment
                if exact
                else path_fragment in item["path"]
            )
        ]

    # -- routing ------------------------------------------------------------

    @staticmethod
    def _ok(data: Any) -> httpx.Response:
        return httpx.Response(200, json={"code": 0, "message": "success", "data": data})

    @staticmethod
    def _error(code: int, message: str) -> httpx.Response:
        return httpx.Response(200, json={"code": code, "message": message, "data": None})

    def _dataset_payload(self, dataset: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "id": dataset["id"],
            "name": dataset["name"],
            "permission": dataset["permission"],
            "chunk_method": dataset["chunk_method"],
            "embedding_model": dataset["embedding_model"],
            "document_count": len(self.documents.get(dataset["id"], [])),
            "chunk_count": 0,
        }

    def _connector_payload(self, connector: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "id": connector["id"],
            "name": connector["name"],
            "source": connector["source"],
            "status": connector["status"],
            "refresh_freq": 15,
            "prune_freq": 1440,
            "config": connector["config"],
        }

    def handle(self, request: httpx.Request) -> httpx.Response:
        """Serve one request from the RAGFlow client."""
        method = request.method
        path = request.url.path
        authorization = request.headers.get("authorization", "")
        api_key = authorization.removeprefix("Bearer ").strip()
        payload: dict[str, Any] = {}
        if request.content and "json" in request.headers.get("content-type", ""):
            payload = json.loads(request.content.decode("utf-8"))
        self.requests.append(
            {
                "method": method,
                "path": path,
                "body": payload,
                "key": api_key,
                "params": dict(request.url.params),
            }
        )

        if method == "GET" and path == "/api/v1/system/version":
            return self._ok("v0.27.3")
        if method == "GET" and path == "/api/v1/models":
            return self._ok(
                [{"model_id": self.model_id, "name": self.model_name, "type": "embedding"}]
            )
        if method == "GET" and path == "/api/v1/datasets":
            wanted = request.url.params.get("name")
            items = [
                self._dataset_payload(item)
                for item in self.datasets.values()
                if item["owner"] == api_key and (not wanted or item["name"] == wanted)
            ]
            return self._ok(items)
        if method == "POST" and path == "/api/v1/datasets":
            dataset_id = self._next("ds")
            self.datasets[dataset_id] = {
                "id": dataset_id,
                "name": payload.get("name", ""),
                "permission": payload.get("permission", "me"),
                "chunk_method": payload.get("chunk_method", "naive"),
                "embedding_model": payload.get("embedding_model", ""),
                "owner": api_key,
                "connectors": [],
                "parser_config": payload.get("parser_config", {}),
            }
            return self._ok(self._dataset_payload(self.datasets[dataset_id]))
        if method == "DELETE" and path == "/api/v1/datasets":
            for dataset_id in payload.get("ids", []):
                self.datasets.pop(dataset_id, None)
                self.documents.pop(dataset_id, None)
            return self._ok(True)
        if method == "POST" and path == "/api/v1/retrieval":
            for dataset_id in payload.get("dataset_ids", []):
                dataset = self.datasets.get(dataset_id)
                if dataset is None or dataset["owner"] != api_key:
                    if self.leak_cross_tenant:
                        return self._ok(
                            {
                                "total": 1,
                                "chunks": [
                                    {
                                        "content": "leaked chunk from another tenant",
                                        "dataset_id": dataset_id,
                                        "similarity": 0.9,
                                    }
                                ],
                            }
                        )
                    return self._error(102, "you don't own the dataset")
            if self.leak_codeword:
                return self._ok(
                    {
                        "total": 1,
                        "chunks": [
                            {
                                "content": "drive2rag-codeword leaked",
                                "dataset_id": payload["dataset_ids"][0],
                            }
                        ],
                    }
                )
            return self._ok({"total": 0, "chunks": []})

        if path.startswith("/api/v1/datasets/"):
            parts = path[len("/api/v1/datasets/") :].split("/")
            dataset_id = parts[0]
            dataset = self.datasets.get(dataset_id)
            if dataset is None:
                return self._error(102, "dataset not found")
            if dataset["owner"] != api_key:
                return self._error(108, "permission denied")
            tail = parts[1:]
            if not tail and method == "PUT":
                dataset["connectors"] = payload.get("connectors", [])
                return self._ok(
                    {"id": dataset_id, "connectors": dataset["connectors"]}
                )
            if tail[:1] == ["documents"]:
                if len(tail) == 1 and method == "POST":
                    document = {
                        "id": self._next("doc"),
                        "name": "probe.txt",
                        "run": "UNSTART",
                        "progress": 0.0,
                        "chunk_count": 0,
                    }
                    self.documents.setdefault(dataset_id, []).append(document)
                    return self._ok([document])
                if len(tail) == 1 and method == "GET":
                    docs = self.documents.get(dataset_id, [])
                    return self._ok({"total": len(docs), "docs": list(docs)})
                if len(tail) == 1 and method == "DELETE":
                    wanted = set(payload.get("ids", []))
                    self.documents[dataset_id] = [
                        doc
                        for doc in self.documents.get(dataset_id, [])
                        if doc["id"] not in wanted
                    ]
                    return self._ok(True)
                if len(tail) == 2 and tail[1] == "parse" and method == "POST":
                    wanted = set(payload.get("document_ids", []))
                    for doc in self.documents.get(dataset_id, []):
                        if doc["id"] in wanted:
                            doc["run"] = self.document_run
                            doc["progress"] = 1.0
                            doc["chunk_count"] = 1
                    return self._ok({"success_count": len(wanted)})

        if method == "GET" and path == "/api/v1/connectors":
            items = [
                self._connector_payload(item)
                for item in self.connectors.values()
                if item["owner"] == api_key
            ]
            return self._ok(items)
        if method == "POST" and path == "/api/v1/connectors":
            connector_id = self._next("conn")
            self.connectors[connector_id] = {
                "id": connector_id,
                "name": payload.get("name", ""),
                "source": payload.get("source", "webdav"),
                "status": "0",
                "owner": api_key,
                "config": payload.get("config", {}),
            }
            return self._ok(self._connector_payload(self.connectors[connector_id]))
        if path.startswith("/api/v1/connectors/"):
            parts = path[len("/api/v1/connectors/") :].split("/")
            connector_id = parts[0]
            connector = self.connectors.get(connector_id)
            if connector is None:
                return self._error(102, "connector not found")
            if connector["owner"] != api_key:
                return self._error(108, "permission denied")
            tail = parts[1:]
            if tail == ["test"] and method == "POST":
                if self.webdav_test_ok:
                    self.requests[-1]["test_body"] = payload
                    return self._ok(True)
                return self._error(102, "cannot connect to the WebDAV server")
            if tail == ["logs"] and method == "GET":
                return self._ok(
                    {
                        "total": 1,
                        "logs": [
                            {
                                "status": "3",
                                "task_type": "sync",
                                "new_docs_indexed": 0,
                                "total_docs_indexed": 0,
                                "docs_removed_from_index": 0,
                                "error_msg": "",
                            }
                        ],
                    }
                )
            if not tail and method == "DELETE":
                self.connectors.pop(connector_id, None)
                return self._ok(True)
        return self._error(404, "no route for " + method + " " + path)


class FakeDocker:
    """Fake command runner for docker and docker exec invocations."""

    def __init__(
        self,
        *,
        docker_ok: bool = True,
        containers: tuple[str, ...] = EXPECTED_CONTAINERS,
        container_status: str = "Up 5 minutes (healthy)",
        mcp_command: list[str] | None = None,
        tei_outputs: Mapping[str, str] | None = None,
    ) -> None:
        self.docker_ok = docker_ok
        self.containers = list(containers)
        self.container_status = container_status
        self.mcp_command = (
            mcp_command
            if mcp_command is not None
            else [
                "--init-model-provider-tables",
                "--enable-mcpserver",
                "--mcp-host=0.0.0.0",
                "--mcp-port=9382",
                "--mcp-mode=host",
            ]
        )
        self.tei_outputs = dict(tei_outputs or {})
        self.calls: list[list[str]] = []

    def run(
        self,
        argv: Any,
        *,
        check: bool = True,
        timeout: float | None = None,
        input_text: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        args = [str(item) for item in argv]
        self.calls.append(args)
        if args[:2] == ["docker", "version"]:
            if not self.docker_ok:
                return CommandResult(tuple(args), 1, "", "Cannot connect to the Docker daemon")
            return CommandResult(tuple(args), 0, "29.0.0\n", "")
        if args[:2] == ["docker", "ps"]:
            if not self.docker_ok:
                return CommandResult(tuple(args), 1, "", "daemon not running")
            body = "\n".join(name + "|" + self.container_status for name in self.containers)
            return CommandResult(tuple(args), 0, body + "\n", "")
        if args[:2] == ["docker", "inspect"]:
            if "{{json .Config.Cmd}}" in args:
                return CommandResult(tuple(args), 0, json.dumps(self.mcp_command), "")
            if "{{.State.Running}}" in args:
                return CommandResult(tuple(args), 0, "true", "")
            return CommandResult(tuple(args), 0, "{}", "")
        if args[:3] == ["docker", "exec", "ragflow"]:
            url = args[6] if len(args) > 6 else ""
            key = "rerank" if "rerank" in url else "embed"
            output = self.tei_outputs.get(key, "ok 200 42")
            return CommandResult(tuple(args), 0, output + "\n", "")
        return CommandResult(tuple(args), 0, "", "")
