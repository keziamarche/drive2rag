"""Client for the official RAGFlow /api/v1 REST API.

Hard boundary
-------------
This module talks to RAGFlow over HTTP only. It never opens the RAGFlow MySQL
database, never imports a database driver and never shells into the container to
read private tables. Every read and write below maps to a documented /api/v1
route; the exact request shapes follow the v0.27.3 source-level contract that
was verified against a real deployment (the project research notes carry the
file:line evidence).

Two behaviours are deliberate:

* Dataset creation always disables the four chat-LLM features. drive2rag is
  retrieval only, so auto_keywords, auto_questions, raptor and graphrag are
  pinned to 0/false in every dataset it creates.
* WebDAV connectors are created against the internal container URL
  (http://nextcloud/remote.php/dav/files/<user>) and always carry
  sync_deleted_files plus the configured excluded_paths.

Note on excluded_paths: the RAGFlow v0.27.3 WebDAV connector recurses the whole
remote_path and does not read an exclusion list yet. drive2rag still records the
list in the connector config (RAGFlow stores config as opaque JSON) so the
intent travels with the connector and future versions that read it behave
correctly; the CLI also binds a narrow remote_path (for example /Personal) so
the default exclusions are not needed for correctness today.

Security
--------
Connector responses echo the WebDAV password; this client strips everything
except id/name/source/status before returning, so credentials cannot leak into
a report, a test assertion or a log line. The API key is stored privately and
never appears in repr() or in an exception message.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

__all__ = [
    "CHAT_LLM_PARSER_DEFAULTS",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CONNECTOR_REFRESH_FREQ",
    "DEFAULT_EMBEDDING_INSTANCE",
    "DEFAULT_EMBEDDING_PROVIDER",
    "DEFAULT_PRUNE_FREQ",
    "DEFAULT_TIMEOUT_SECS",
    "Connector",
    "ConnectorLog",
    "Dataset",
    "Document",
    "ModelRef",
    "ProbeResult",
    "RAGFlowAuthError",
    "RAGFlowClient",
    "RAGFlowError",
    "RAGFlowPermissionError",
    "RetrievalHit",
    "RetrievalResult",
    "disabled_chat_llm_parser_config",
]

#: HuggingFace factory instance/service name rendered by Part 1 for TEI.
DEFAULT_EMBEDDING_INSTANCE = "tei-embed"
DEFAULT_EMBEDDING_PROVIDER = "HuggingFace"

#: Connector schedule units: refresh/prune are MINUTES, timeout is SECONDS.
DEFAULT_CONNECTOR_REFRESH_FREQ = 15
DEFAULT_PRUNE_FREQ = 1440
DEFAULT_TIMEOUT_SECS = 1740
DEFAULT_BATCH_SIZE = 2

#: The only parser settings drive2rag ever writes for the chat-LLM switches.
CHAT_LLM_PARSER_DEFAULTS: dict[str, Any] = {
    "auto_keywords": 0,
    "auto_questions": 0,
    "raptor": {"use_raptor": False},
    "graphrag": {"use_graphrag": False},
}

DEFAULT_CHUNK_TOKEN_NUM = 512


class RAGFlowError(RuntimeError):
    """Raised when RAGFlow returns a business error or cannot be reached."""

    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class RAGFlowAuthError(RAGFlowError):
    """Raised when the API key is missing, invalid or revoked."""


class RAGFlowPermissionError(RAGFlowError):
    """Raised when the calling tenant may not touch the requested resource."""


@dataclass(frozen=True)
class Dataset:
    """One RAGFlow dataset (knowledge base)."""

    id: str
    name: str
    permission: str
    chunk_method: str
    embedding_model: str
    document_count: int = 0
    chunk_count: int = 0


@dataclass(frozen=True)
class Connector:
    """One data-source connector (WebDAV in this project)."""

    id: str
    name: str
    source: str
    status: str
    refresh_freq: int | None = None
    prune_freq: int | None = None


@dataclass(frozen=True)
class ConnectorLog:
    """One row of GET /connectors/{id}/logs."""

    status: str
    task_type: str
    new_docs_indexed: int = 0
    total_docs_indexed: int = 0
    docs_removed_from_index: int = 0
    error_msg: str = ""

    @property
    def done(self) -> bool:
        """Return True for the terminal DONE status."""
        return self.status == "3"

    @property
    def failed(self) -> bool:
        """Return True for the terminal FAIL status."""
        return self.status == "4"


@dataclass(frozen=True)
class Document:
    """One document inside a dataset."""

    id: str
    name: str
    run: str = "UNSTART"
    progress: float = 0.0
    chunk_count: int = 0

    @property
    def done(self) -> bool:
        """Return True when parsing finished successfully."""
        return self.run.upper() == "DONE"

    @property
    def failed(self) -> bool:
        """Return True when parsing failed."""
        return self.run.upper() == "FAIL"


@dataclass(frozen=True)
class ModelRef:
    """One tenant model reference used for dataset creation."""

    model_id: str
    name: str
    model_type: str = "embedding"


@dataclass(frozen=True)
class RetrievalHit:
    """One retrieved chunk, reduced to the fields drive2rag reasons about."""

    content: str
    similarity: float = 0.0
    dataset_id: str = ""
    document_keyword: str = ""


@dataclass(frozen=True)
class RetrievalResult:
    """Result of POST /api/v1/retrieval."""

    total: int
    hits: tuple[RetrievalHit, ...] = ()

    def contains(self, needle: str) -> bool:
        """Return True when any hit content contains needle."""
        return any(needle in hit.content for hit in self.hits)


@dataclass(frozen=True)
class ProbeResult:
    """Health probe outcome for doctor."""

    ok: bool
    detail: str


def disabled_chat_llm_parser_config(
    *, chunk_token_num: int = DEFAULT_CHUNK_TOKEN_NUM
) -> dict[str, Any]:
    """Return a fresh parser_config with all four chat-LLM features off.

    auto_keywords and auto_questions are integers in RAGFlow (0..32 and 0..10);
    raptor and graphrag are nested objects. The request model is strict, so the
    exact types matter.
    """
    config: dict[str, Any] = {"chunk_token_num": int(chunk_token_num)}
    config.update(
        {
            "auto_keywords": 0,
            "auto_questions": 0,
            "raptor": {"use_raptor": False},
            "graphrag": {"use_graphrag": False},
        }
    )
    return config


def _normalise_paths(paths: Iterable[str] | None) -> list[str]:
    """Validate and normalise WebDAV exclusion paths."""
    if not paths:
        return []
    normalised: list[str] = []
    for raw in paths:
        if not isinstance(raw, str):
            raise RAGFlowError("excluded_paths entries must be strings")
        value = raw.strip()
        if not value.startswith("/"):
            raise RAGFlowError(
                "excluded_paths entries must start with '/', got " + repr(raw)
            )
        normalised.append(value)
    return normalised


class RAGFlowClient:
    """Thin, testable wrapper around the official RAGFlow REST API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not base_url:
            raise RAGFlowError("a RAGFlow API base URL is required")
        if not api_key or not str(api_key).strip():
            raise RAGFlowAuthError("a RAGFlow API key is required")
        self.base_url = str(base_url).rstrip("/")
        self._api_key = str(api_key).strip()
        if http_client is not None:
            self._client = http_client
        else:
            self._client = httpx.Client(
                base_url=self.base_url,
                headers={"Authorization": "Bearer " + self._api_key},
                transport=transport,
                timeout=timeout,
                follow_redirects=True,
            )

    # -- plumbing -----------------------------------------------------------

    def __repr__(self) -> str:
        return "RAGFlowClient(base_url=" + repr(self.base_url) + ", api_key=***)"

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> "RAGFlowClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        params: Mapping[str, Any] | None = None,
        files: Any = None,
        data: Mapping[str, Any] | None = None,
    ) -> Any:
        """Issue one request and unwrap the RAGFlow response envelope."""
        try:
            response = self._client.request(
                method,
                path,
                json=json_body,
                params=dict(params) if params else None,
                files=files,
                data=dict(data) if data else None,
            )
        except httpx.HTTPError as error:
            raise RAGFlowError(
                "RAGFlow API is not reachable at "
                + self.base_url
                + " ("
                + type(error).__name__
                + ")"
            ) from None
        if response.status_code == 401:
            raise RAGFlowAuthError(
                "RAGFlow rejected the API key (HTTP 401)", status_code=401
            )
        try:
            document = response.json()
        except ValueError:
            raise RAGFlowError(
                "RAGFlow returned a non-JSON response (HTTP "
                + str(response.status_code)
                + ")",
                status_code=response.status_code,
            ) from None
        if not isinstance(document, dict):
            raise RAGFlowError(
                "RAGFlow returned an unexpected payload shape",
                status_code=response.status_code,
            )
        code = document.get("code")
        numeric = code if isinstance(code, int) else None
        if numeric in (401, 109):
            raise RAGFlowAuthError(
                str(document.get("message") or "authentication failed"),
                code=numeric,
                status_code=response.status_code,
            )
        if numeric in (403, 108):
            raise RAGFlowPermissionError(
                str(document.get("message") or "permission denied"),
                code=numeric,
                status_code=response.status_code,
            )
        if (numeric is not None and numeric != 0) or response.status_code >= 400:
            raise RAGFlowError(
                str(document.get("message") or ("HTTP " + str(response.status_code))),
                code=numeric,
                status_code=response.status_code,
            )
        return document.get("data")

    @staticmethod
    def _as_mapping(payload: Any, what: str) -> Mapping[str, Any]:
        if not isinstance(payload, Mapping):
            raise RAGFlowError("RAGFlow " + what + " response had an unexpected shape")
        return payload

    # -- system -------------------------------------------------------------

    def version(self) -> str:
        """Return the RAGFlow version string."""
        payload = self._request("GET", "/api/v1/system/version")
        return str(payload) if payload is not None else ""

    def probe(self) -> ProbeResult:
        """Return a doctor-friendly health result without raising."""
        try:
            version = self.version()
        except RAGFlowAuthError as error:
            return ProbeResult(True, "reachable, key rejected: " + error.message)
        except RAGFlowError as error:
            return ProbeResult(False, error.message)
        return ProbeResult(True, "version " + (version or "unknown"))

    # -- models -------------------------------------------------------------

    def list_models(self, model_type: str = "embedding") -> tuple[ModelRef, ...]:
        """List the tenant's models of one type."""
        payload = self._request("GET", "/api/v1/models", params={"type": str(model_type)})
        items = payload if isinstance(payload, list) else []
        refs: list[ModelRef] = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            model_id = item.get("model_id") or item.get("id")
            name = item.get("name") or item.get("model")
            if model_id and name:
                refs.append(
                    ModelRef(str(model_id), str(name), str(item.get("type") or model_type))
                )
        return tuple(refs)

    def resolve_model_id(self, name: str, model_type: str = "embedding") -> str | None:
        """Return the tenant model id for name, or None when it is not listed."""
        wanted = str(name).strip()
        for ref in self.list_models(model_type):
            if ref.name == wanted:
                return ref.model_id
        return None

    @staticmethod
    def embedding_model_ref(
        embed_model: str,
        *,
        instance: str = DEFAULT_EMBEDDING_INSTANCE,
        provider: str = DEFAULT_EMBEDDING_PROVIDER,
    ) -> str:
        """Return the model@instance@provider reference for a local TEI model."""
        return str(embed_model) + "@" + instance + "@" + provider

    # -- datasets -----------------------------------------------------------

    @staticmethod
    def _dataset_from(payload: Mapping[str, Any]) -> Dataset:
        return Dataset(
            id=str(payload.get("id") or ""),
            name=str(payload.get("name") or ""),
            permission=str(payload.get("permission") or ""),
            chunk_method=str(
                payload.get("chunk_method") or payload.get("parser_id") or ""
            ),
            embedding_model=str(
                payload.get("embedding_model") or payload.get("embd_id") or ""
            ),
            document_count=int(payload.get("document_count") or 0),
            chunk_count=int(payload.get("chunk_count") or 0),
        )

    def list_datasets(
        self, *, name: str | None = None, page_size: int = 100
    ) -> tuple[Dataset, ...]:
        """List datasets, optionally filtering by exact name."""
        params: dict[str, Any] = {
            "page": 1,
            "page_size": max(1, min(int(page_size), 100)),
        }
        if name:
            params["name"] = name
        payload = self._request("GET", "/api/v1/datasets", params=params)
        items: Sequence[Any]
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, Mapping):
            nested = payload.get("data")
            items = nested if isinstance(nested, list) else []
        else:
            items = []
        datasets = [
            self._dataset_from(item) for item in items if isinstance(item, Mapping)
        ]
        if name:
            datasets = [item for item in datasets if item.name == name]
        return tuple(datasets)

    def find_dataset(self, name: str) -> Dataset | None:
        """Return the dataset named name (exact match) or None."""
        for dataset in self.list_datasets(name=name):
            if dataset.name == name:
                return dataset
        return None

    def create_dataset(
        self,
        name: str,
        *,
        permission: str = "me",
        chunk_method: str = "naive",
        embedding_model: str | None = None,
        parser_config: Mapping[str, Any] | None = None,
        description: str | None = None,
    ) -> Dataset:
        """Create a dataset with the chat-LLM features pinned off."""
        if permission not in ("me", "team"):
            raise RAGFlowError(
                "permission must be 'me' or 'team', got " + repr(permission)
            )
        body: dict[str, Any] = {
            "name": str(name),
            "permission": permission,
            "chunk_method": str(chunk_method),
            "parser_config": dict(
                parser_config
                if parser_config is not None
                else disabled_chat_llm_parser_config()
            ),
        }
        if embedding_model:
            body["embedding_model"] = str(embedding_model)
        if description:
            body["description"] = str(description)
        payload = self._request("POST", "/api/v1/datasets", json_body=body)
        return self._dataset_from(self._as_mapping(payload, "dataset"))

    def delete_datasets(self, dataset_ids: Sequence[str]) -> None:
        """Delete one or more datasets and their documents."""
        ids = [str(item) for item in dataset_ids if item]
        if not ids:
            return
        self._request("DELETE", "/api/v1/datasets", json_body={"ids": ids})

    def update_dataset_connectors(
        self, dataset_id: str, connectors: Sequence[Mapping[str, Any]]
    ) -> Mapping[str, Any]:
        """Bind exactly connectors to a dataset.

        RAGFlow treats the array as the complete binding set: any connector not
        listed is unbound. Pass an empty list to unbind everything.
        """
        body = {"connectors": [dict(item) for item in connectors]}
        payload = self._request(
            "PUT", "/api/v1/datasets/" + str(dataset_id), json_body=body
        )
        return payload if isinstance(payload, Mapping) else {}

    def bind_connector(
        self, dataset_id: str, connector_id: str, *, auto_parse: bool = True
    ) -> None:
        """Bind one connector to one dataset, triggering an immediate sync."""
        self.update_dataset_connectors(
            dataset_id, [{"id": str(connector_id), "auto_parse": bool(auto_parse)}]
        )

    # -- connectors ---------------------------------------------------------

    @staticmethod
    def _connector_from(payload: Mapping[str, Any]) -> Connector:
        refresh = payload.get("refresh_freq")
        prune = payload.get("prune_freq")
        return Connector(
            id=str(payload.get("id") or ""),
            name=str(payload.get("name") or ""),
            source=str(payload.get("source") or ""),
            status=str(payload.get("status") or ""),
            refresh_freq=int(refresh) if isinstance(refresh, int) else None,
            prune_freq=int(prune) if isinstance(prune, int) else None,
        )

    def list_connectors(self) -> tuple[Connector, ...]:
        """List the tenant's connectors (never echoes credentials)."""
        payload = self._request("GET", "/api/v1/connectors")
        items = payload if isinstance(payload, list) else []
        return tuple(
            self._connector_from(item) for item in items if isinstance(item, Mapping)
        )

    def find_connector(self, name: str) -> Connector | None:
        """Return the connector named name or None."""
        for connector in self.list_connectors():
            if connector.name == name:
                return connector
        return None

    @staticmethod
    def webdav_connector_config(
        *,
        base_url: str,
        username: str,
        password: str,
        remote_path: str = "/",
        excluded_paths: Iterable[str] | None = None,
        sync_deleted_files: bool = True,
        allow_images: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> dict[str, Any]:
        """Return the config object for a WebDAV connector.

        base_url must be the internal container URL. The reference host uses
        http://nextcloud/remote.php/dav/files/<user> because the RAGFlow
        container joins the Nextcloud network and cannot reach a public or
        tailnet URL.
        """
        if not str(base_url).startswith(("http://", "https://")):
            raise RAGFlowError("base_url must start with http:// or https://")
        if not username or not password:
            raise RAGFlowError("WebDAV credentials are required")
        trimmed = str(remote_path).strip("/")
        return {
            "base_url": str(base_url).rstrip("/"),
            "remote_path": "/" + trimmed if trimmed else "/",
            "credentials": {"username": str(username), "password": str(password)},
            "sync_deleted_files": bool(sync_deleted_files),
            "allow_images": bool(allow_images),
            "batch_size": max(1, int(batch_size)),
            "excluded_paths": _normalise_paths(excluded_paths),
        }

    def create_webdav_connector(
        self,
        name: str,
        *,
        base_url: str,
        username: str,
        password: str,
        remote_path: str = "/",
        excluded_paths: Iterable[str] | None = None,
        sync_deleted_files: bool = True,
        allow_images: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
        refresh_freq: int = DEFAULT_CONNECTOR_REFRESH_FREQ,
        prune_freq: int = DEFAULT_PRUNE_FREQ,
        timeout_secs: int = DEFAULT_TIMEOUT_SECS,
    ) -> Connector:
        """Create a WebDAV connector and return a credential-free view of it."""
        config = self.webdav_connector_config(
            base_url=base_url,
            username=username,
            password=password,
            remote_path=remote_path,
            excluded_paths=excluded_paths,
            sync_deleted_files=sync_deleted_files,
            allow_images=allow_images,
            batch_size=batch_size,
        )
        body = {
            "name": str(name),
            "source": "webdav",
            "config": config,
            "refresh_freq": int(refresh_freq),
            "prune_freq": int(prune_freq),
            "timeout_secs": int(timeout_secs),
        }
        payload = self._request("POST", "/api/v1/connectors", json_body=body)
        return self._connector_from(self._as_mapping(payload, "connector"))

    def test_webdav_connector(
        self,
        *,
        connector_id: str | None = None,
        base_url: str,
        username: str,
        password: str,
        remote_path: str = "/",
    ) -> bool:
        """Validate WebDAV settings with POST /connectors/{id}/test.

        RAGFlow never reuses the stored config for a saved connector, so the
        credentials are supplied again here. The response only reports whether
        a PROPFIND on remote_path succeeded.
        """
        trimmed = str(remote_path).strip("/")
        body = {
            "source": "webdav",
            "config": {
                "base_url": str(base_url).rstrip("/"),
                "remote_path": "/" + trimmed if trimmed else "/",
                "credentials": {"username": str(username), "password": str(password)},
            },
        }
        path = (
            "/api/v1/connectors/" + str(connector_id) + "/test"
            if connector_id
            else "/api/v1/connectors/webdav/test"
        )
        payload = self._request("POST", path, json_body=body)
        return bool(payload)

    def delete_connector(self, connector_id: str) -> None:
        """Delete one connector (documents in bound datasets are kept)."""
        if not connector_id:
            return
        self._request("DELETE", "/api/v1/connectors/" + str(connector_id))

    def connector_logs(
        self, connector_id: str, *, page_size: int = 10
    ) -> tuple[ConnectorLog, ...]:
        """Return the most recent sync/prune rows for a connector."""
        payload = self._request(
            "GET",
            "/api/v1/connectors/" + str(connector_id) + "/logs",
            params={"page": 1, "page_size": max(1, min(int(page_size), 100))},
        )
        mapping = payload if isinstance(payload, Mapping) else {}
        logs = mapping.get("logs") if isinstance(mapping.get("logs"), list) else []
        rows: list[ConnectorLog] = []
        for item in logs:
            if not isinstance(item, Mapping):
                continue
            rows.append(
                ConnectorLog(
                    status=str(item.get("status") or ""),
                    task_type=str(item.get("task_type") or ""),
                    new_docs_indexed=_as_int(item.get("new_docs_indexed")),
                    total_docs_indexed=_as_int(item.get("total_docs_indexed")),
                    docs_removed_from_index=_as_int(
                        item.get("docs_removed_from_index")
                    ),
                    error_msg=str(item.get("error_msg") or ""),
                )
            )
        return tuple(rows)

    def wait_for_sync(
        self,
        connector_id: str,
        *,
        timeout: float = 120.0,
        interval: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> ConnectorLog | None:
        """Poll sync logs until the newest SYNC row is terminal or time is up."""
        deadline = clock() + max(0.0, float(timeout))
        latest: ConnectorLog | None = None
        while True:
            rows = self.connector_logs(connector_id, page_size=5)
            latest = None
            for row in rows:
                if row.task_type.lower() == "sync":
                    latest = row
                    break
            if latest is not None and (
                latest.done or latest.failed or latest.status == "2"
            ):
                return latest
            if clock() >= deadline:
                return latest
            sleep(interval)

    # -- documents ----------------------------------------------------------

    @staticmethod
    def _document_from(payload: Mapping[str, Any]) -> Document:
        return Document(
            id=str(payload.get("id") or ""),
            name=str(payload.get("name") or ""),
            run=str(payload.get("run") or "UNSTART"),
            progress=_as_float(payload.get("progress")),
            chunk_count=_as_int(payload.get("chunk_count")),
        )

    def upload_text_document(
        self, dataset_id: str, name: str, content: str
    ) -> Document:
        """Upload one small UTF-8 text document (used by the isolation audit)."""
        payload = self._request(
            "POST",
            "/api/v1/datasets/" + str(dataset_id) + "/documents",
            params={"type": "local"},
            files={"file": (str(name), str(content).encode("utf-8"), "text/plain")},
        )
        items = payload if isinstance(payload, list) else []
        if not items or not isinstance(items[0], Mapping):
            raise RAGFlowError("RAGFlow did not accept the probe document")
        return self._document_from(items[0])

    def parse_documents(self, dataset_id: str, document_ids: Sequence[str]) -> None:
        """Trigger parsing (chunking and embedding) for the given documents."""
        ids = [str(item) for item in document_ids if item]
        if not ids:
            return
        self._request(
            "POST",
            "/api/v1/datasets/" + str(dataset_id) + "/documents/parse",
            json_body={"document_ids": ids},
        )

    def list_documents(
        self, dataset_id: str, *, keywords: str | None = None, page_size: int = 100
    ) -> tuple[Document, ...]:
        """List documents of a dataset."""
        params: dict[str, Any] = {
            "page": 1,
            "page_size": max(1, min(int(page_size), 100)),
        }
        if keywords:
            params["keywords"] = str(keywords)
        payload = self._request(
            "GET", "/api/v1/datasets/" + str(dataset_id) + "/documents", params=params
        )
        mapping = payload if isinstance(payload, Mapping) else {}
        docs = mapping.get("docs") if isinstance(mapping.get("docs"), list) else []
        return tuple(
            self._document_from(item) for item in docs if isinstance(item, Mapping)
        )

    def delete_documents(self, dataset_id: str, document_ids: Sequence[str]) -> None:
        """Delete documents from a dataset."""
        ids = [str(item) for item in document_ids if item]
        if not ids:
            return
        self._request(
            "DELETE",
            "/api/v1/datasets/" + str(dataset_id) + "/documents",
            json_body={"ids": ids},
        )

    def wait_for_documents(
        self,
        dataset_id: str,
        document_ids: Sequence[str],
        *,
        timeout: float = 180.0,
        interval: float = 3.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> tuple[Document, ...]:
        """Poll until every requested document is DONE or FAIL, or time is up."""
        wanted = {str(item) for item in document_ids if item}
        deadline = clock() + max(0.0, float(timeout))
        latest: tuple[Document, ...] = ()
        while True:
            docs = self.list_documents(dataset_id)
            latest = tuple(doc for doc in docs if doc.id in wanted)
            if latest and len(latest) == len(wanted):
                if all(doc.done or doc.failed for doc in latest):
                    return latest
            if clock() >= deadline:
                return latest
            sleep(interval)

    # -- retrieval ----------------------------------------------------------

    @staticmethod
    def _retrieval_from(payload: Any) -> RetrievalResult:
        mapping = payload if isinstance(payload, Mapping) else {}
        chunks = mapping.get("chunks") if isinstance(mapping.get("chunks"), list) else []
        hits: list[RetrievalHit] = []
        for chunk in chunks:
            if not isinstance(chunk, Mapping):
                continue
            hits.append(
                RetrievalHit(
                    content=str(chunk.get("content") or ""),
                    similarity=_as_float(chunk.get("similarity")),
                    dataset_id=str(chunk.get("dataset_id") or ""),
                    document_keyword=str(
                        chunk.get("document_keyword") or chunk.get("document_id") or ""
                    ),
                )
            )
        total = _as_int(mapping.get("total"))
        return RetrievalResult(total=total if total else len(hits), hits=tuple(hits))

    def retrieve(
        self,
        question: str,
        dataset_ids: Sequence[str],
        *,
        page_size: int = 10,
        similarity_threshold: float = 0.2,
        vector_similarity_weight: float = 0.3,
        rerank_id: str | None = None,
        highlight: bool = False,
    ) -> RetrievalResult:
        """Run hybrid retrieval against one or more datasets.

        RAGFlow only authorises the datasets the calling API key owns or shares;
        passing a foreign dataset id is exactly the cross-tenant attack the
        doctor audit performs.
        """
        if not question or not str(question).strip():
            raise RAGFlowError("a retrieval question is required")
        ids = [str(item) for item in dataset_ids if item]
        if not ids:
            raise RAGFlowError("at least one dataset id is required")
        body: dict[str, Any] = {
            "question": str(question),
            "dataset_ids": ids,
            "page": 1,
            "page_size": max(1, int(page_size)),
            "similarity_threshold": float(similarity_threshold),
            "vector_similarity_weight": float(vector_similarity_weight),
        }
        if rerank_id:
            body["rerank_id"] = str(rerank_id)
        if highlight:
            body["highlight"] = True
        payload = self._request("POST", "/api/v1/retrieval", json_body=body)
        return self._retrieval_from(payload)


def _as_int(value: Any) -> int:
    """Coerce a JSON number or string to int, defaulting to 0."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _as_float(value: Any) -> float:
    """Coerce a JSON number or string to float, defaulting to 0.0."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
