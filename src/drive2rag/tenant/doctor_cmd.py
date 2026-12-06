"""The 'drive2rag doctor' command: stack health plus cross-tenant guardrails.

Two layers are checked:

Infrastructure
  Docker daemon, the expected container set, the published Nextcloud endpoint,
  WebDAV reachability, the two TEI services (/embed and /rerank), the RAGFlow
  API, the MCP endpoint and the hard gate that RAGFlow must be running with
  --mcp-mode=host. A self-host MCP deployment is a FAIL, not a warning: host
  mode is what makes the API key decide tenant scope.

Isolation audit (--security-audit)
  With two provisioned tenants, A and B:
  * B must be able to search its own private dataset and the family dataset;
  * A plants a document with a random codeword in its private dataset, and B
    must get zero hits for that codeword;
  * B must be blocked when it passes A's dataset id to /api/v1/retrieval - a
    business error or an empty result is a PASS, any chunk is a FAIL.
  The probe document is always deleted again.

Everything is injectable (command runner, httpx transport, client factory,
sleep/clock), so the whole doctor runs offline under pytest.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from drive2rag.config import Drive2RagConfig
from drive2rag.infra.templates import (
    COMPOSE_FILENAME,
    NEXTCLOUD_STACK_DIR,
    RAGFLOW_STACK_DIR,
)
from drive2rag.tenant.nextcloud_occ import (
    CommandResult,
    OccCommandRunner,
    SubprocessOccRunner,
)
from drive2rag.tenant.ragflow_api import RAGFlowClient, RAGFlowError
from drive2rag.tenant.state import TenantRecord, TenantStore

__all__ = [
    "DOCTOR_PASS",
    "DOCTOR_WARN",
    "DOCTOR_FAIL",
    "DOCTOR_SKIP",
    "EXPECTED_CONTAINERS",
    "Check",
    "DoctorReport",
    "StackDoctor",
    "TeiProbe",
]

DOCTOR_PASS = "PASS"
DOCTOR_WARN = "WARN"
DOCTOR_FAIL = "FAIL"
DOCTOR_SKIP = "SKIP"

RAGFLOW_CONTAINER = "ragflow"

#: Container names rendered by Part 1. A missing one is a hard failure.
EXPECTED_CONTAINERS: tuple[str, ...] = (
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

#: In-network TEI endpoints (the TEI containers are not published to the host).
TEI_EMBED_URL = "http://tei-embed:80/embed"
TEI_RERANK_URL = "http://tei-rerank:80/rerank"

TEI_EMBED_PAYLOAD: dict[str, Any] = {
    "inputs": ["drive2rag doctor probe"],
    "truncate": True,
}
TEI_RERANK_PAYLOAD: dict[str, Any] = {
    "query": "drive2rag doctor probe",
    "texts": ["drive2rag doctor probe"],
    "raw_scores": False,
    "return_text": False,
}

#: Probe executed inside the RAGFlow container; it always has python3 because the
#: rendered healthcheck depends on it.
TEI_PROBE_SCRIPT = "\n".join(
    [
        "import json,sys,time,urllib.request",
        "url=sys.argv[1]",
        "payload=json.loads(sys.argv[2])",
        "request=urllib.request.Request(",
        "    url,",
        "    data=json.dumps(payload).encode(),",
        "    headers={'Content-Type': 'application/json'},",
        ")",
        "start=time.monotonic()",
        "try:",
        "    response=urllib.request.urlopen(request,timeout=30)",
        "    print('ok',response.status,round((time.monotonic()-start)*1000))",
        "except Exception as error:",
        "    print('err',type(error).__name__,str(error)[:160])",
    ]
)

#: Datasets used for the isolation probe are always cleaned up.
PROBE_PREFIX = "drive2rag-probe-"


@dataclass(frozen=True)
class Check:
    """One doctor check."""

    name: str
    status: str
    detail: str = ""

    @property
    def ok(self) -> bool:
        """Return True for PASS, WARN and SKIP."""
        return self.status != DOCTOR_FAIL

    @property
    def failed(self) -> bool:
        """Return True for FAIL."""
        return self.status == DOCTOR_FAIL

    def line(self) -> str:
        """Render one report line."""
        return self.status.ljust(4) + " " + self.name.ljust(28) + " " + self.detail


@dataclass(frozen=True)
class DoctorReport:
    """The complete result of one doctor run."""

    checks: tuple[Check, ...]

    @property
    def failures(self) -> tuple[Check, ...]:
        """Return every failing check."""
        return tuple(check for check in self.checks if check.failed)

    @property
    def warnings(self) -> tuple[Check, ...]:
        """Return every warning check."""
        return tuple(check for check in self.checks if check.status == DOCTOR_WARN)

    @property
    def ok(self) -> bool:
        """Return True when no check failed."""
        return not self.failures

    def lines(self) -> list[str]:
        """Render the report as plain text lines."""
        return [check.line() for check in self.checks]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe summary."""
        return {
            "ok": self.ok,
            "failures": len(self.failures),
            "warnings": len(self.warnings),
            "checks": [
                {"name": check.name, "status": check.status, "detail": check.detail}
                for check in self.checks
            ],
        }


class TeiProbe:
    """Probe a TEI service from inside the stack network via docker exec."""

    def __init__(
        self,
        runner: OccCommandRunner,
        *,
        container: str = RAGFLOW_CONTAINER,
        timeout: float = 120.0,
    ) -> None:
        self.runner = runner
        self.container = container
        self.timeout = timeout

    def post(self, url: str, payload: Mapping[str, Any]) -> tuple[bool, str]:
        """Return (ok, detail) for one TEI request."""
        argv = [
            "docker",
            "exec",
            self.container,
            "python3",
            "-c",
            TEI_PROBE_SCRIPT,
            url,
            json.dumps(dict(payload)),
        ]
        result = self.runner.run(argv, check=False, timeout=self.timeout)
        if not result.ok:
            detail = (result.stderr or result.stdout or "").strip().splitlines()
            message = detail[-1] if detail else "exit code " + str(result.returncode)
            return False, "docker exec failed: " + message[:160]
        output = result.stdout.strip().split()
        if not output:
            return False, "probe produced no output"
        if output[0] == "ok" and len(output) >= 2 and output[1].startswith("2"):
            latency = output[2] if len(output) > 2 else "?"
            return True, "HTTP " + output[1] + " in " + latency + "ms"
        if output[0] == "err":
            return False, " ".join(output[1:])[:160]
        return False, "unexpected probe output: " + " ".join(output)[:120]


class StackDoctor:
    """Run every check against a rendered working directory."""

    def __init__(
        self,
        config: Drive2RagConfig,
        workdir: str | os.PathLike[str],
        *,
        runner: OccCommandRunner | None = None,
        transport: httpx.BaseTransport | None = None,
        store: TenantStore | None = None,
        client_factory: Callable[[Drive2RagConfig, str], RAGFlowClient] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        audit_timeout: float = 180.0,
        probe_timeout: float = 10.0,
    ) -> None:
        self.config = config
        self.workdir = Path(workdir)
        self.runner = runner if runner is not None else SubprocessOccRunner()
        self.store = store if store is not None else TenantStore(self.workdir)
        self.client_factory = client_factory
        self.sleep = sleep
        self.clock = clock
        self.audit_timeout = audit_timeout
        self.tei = TeiProbe(self.runner)
        self._http = httpx.Client(
            transport=transport, timeout=probe_timeout, follow_redirects=False
        )

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        """Close the health-probe HTTP client."""
        self._http.close()

    def __enter__(self) -> "StackDoctor":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- helpers ------------------------------------------------------------

    def _get(
        self, url: str, *, headers: Mapping[str, str] | None = None
    ) -> tuple[int | None, str]:
        try:
            response = self._http.get(url, headers=dict(headers) if headers else None)
        except httpx.HTTPError as error:
            return None, type(error).__name__
        return response.status_code, response.text[:200]

    def _request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        auth: tuple[str, str] | None = None,
    ) -> tuple[int | None, str]:
        try:
            response = self._http.request(
                method,
                url,
                headers=dict(headers) if headers else None,
                auth=auth,
            )
        except httpx.HTTPError as error:
            return None, type(error).__name__
        return response.status_code, response.text[:200]

    def _host(self, path: str) -> str:
        return "http://127.0.0.1:" + str(self.config.stack.nextcloud_http_port) + path

    def _ragflow_api(self, path: str) -> str:
        return self.config.endpoints.ragflow_api_url.rstrip("/") + path

    def _tenant_secret(self, record: TenantRecord | None, kind: str) -> str | None:
        if record is None:
            return None
        if kind == "api":
            return self.store.api_key(record.name)
        return self.store.app_password(record.name)

    def _first_ready_tenant(self) -> TenantRecord | None:
        for record in self.store.load():
            if record.complete:
                return record
        return None

    # -- infrastructure checks ---------------------------------------------

    def check_docker_daemon(self) -> Check:
        """Docker must be reachable from this host."""
        result = self.runner.run(
            ["docker", "version", "--format", "{{.Server.Version}}"], check=False
        )
        if not result.ok:
            return Check(
                "docker-daemon",
                DOCTOR_FAIL,
                "docker is not available: " + (result.detail() or "unknown error")[:120],
            )
        return Check("docker-daemon", DOCTOR_PASS, "server " + result.stdout.strip())

    def check_containers(self) -> Check:
        """Every rendered container must be running."""
        result = self.runner.run(
            ["docker", "ps", "--format", "{{.Names}}|{{.Status}}"], check=False
        )
        if not result.ok:
            return Check("containers", DOCTOR_FAIL, "docker ps failed: " + result.detail()[:120])
        running: dict[str, str] = {}
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line or "|" not in line:
                continue
            name, _, status = line.partition("|")
            running[name.strip()] = status.strip()
        missing = [name for name in EXPECTED_CONTAINERS if name not in running]
        if missing:
            return Check("containers", DOCTOR_FAIL, "not running: " + ", ".join(missing))
        unhealthy = [
            name
            for name in EXPECTED_CONTAINERS
            if "unhealthy" in running.get(name, "").lower()
        ]
        if unhealthy:
            return Check("containers", DOCTOR_WARN, "unhealthy: " + ", ".join(unhealthy))
        return Check(
            "containers", DOCTOR_PASS, str(len(EXPECTED_CONTAINERS)) + " containers running"
        )

    def check_rendered_files(self) -> Check:
        """The rendered compose files and .env must exist."""
        missing = [
            str(path)
            for path in (
                self.workdir / NEXTCLOUD_STACK_DIR / COMPOSE_FILENAME,
                self.workdir / RAGFLOW_STACK_DIR / COMPOSE_FILENAME,
                self.workdir / ".env",
            )
            if not path.is_file()
        ]
        if missing:
            return Check(
                "rendered-files",
                DOCTOR_FAIL,
                "missing " + ", ".join(missing) + " (run: drive2rag init)",
            )
        return Check("rendered-files", DOCTOR_PASS, "compose files and .env present")

    def check_nextcloud_http(self) -> Check:
        """The published Nextcloud endpoint must answer status.php."""
        status, body = self._get(self._host("/status.php"))
        if status is None:
            return Check("nextcloud-http", DOCTOR_FAIL, "unreachable (" + body + ")")
        if status != 200:
            return Check("nextcloud-http", DOCTOR_FAIL, "status.php returned HTTP " + str(status))
        installed = False
        try:
            installed = bool(json.loads(body).get("installed"))
        except (json.JSONDecodeError, AttributeError):
            installed = '"installed":true' in body.replace(" ", "")
        if not installed:
            return Check("nextcloud-http", DOCTOR_FAIL, "status.php says installed=false")
        return Check("nextcloud-http", DOCTOR_PASS, "status.php 200, installed=true")

    def check_nextcloud_webdav(self, record: TenantRecord | None = None) -> Check:
        """WebDAV must be reachable; with credentials, member folders must exist."""
        tenant = record or self._first_ready_tenant()
        password = self._tenant_secret(tenant, "app")
        if tenant is not None and password:
            status, detail = self._request(
                "PROPFIND",
                self._host("/remote.php/dav/files/" + tenant.name + "/"),
                headers={"Depth": "0"},
                auth=(tenant.name, password),
            )
            if status == 207:
                return Check(
                    "nextcloud-webdav",
                    DOCTOR_PASS,
                    "PROPFIND 207 as " + tenant.name,
                )
            if status is None:
                return Check("nextcloud-webdav", DOCTOR_FAIL, "unreachable (" + detail + ")")
            return Check(
                "nextcloud-webdav",
                DOCTOR_FAIL,
                "PROPFIND as " + tenant.name + " returned HTTP " + str(status),
            )
        status, detail = self._request("PROPFIND", self._host("/remote.php/dav/"))
        if status is None:
            return Check("nextcloud-webdav", DOCTOR_FAIL, "unreachable (" + detail + ")")
        if status in (401, 207):
            return Check(
                "nextcloud-webdav",
                DOCTOR_PASS,
                "reachable (HTTP " + str(status) + ", no tenant credentials to test with)",
            )
        return Check("nextcloud-webdav", DOCTOR_FAIL, "unexpected HTTP " + str(status))

    def check_tei_embed(self) -> Check:
        """The embedding service must answer /embed."""
        ok, detail = self.tei.post(TEI_EMBED_URL, TEI_EMBED_PAYLOAD)
        return Check("tei-embed", DOCTOR_PASS if ok else DOCTOR_FAIL, detail)

    def check_tei_rerank(self) -> Check:
        """The reranking service must answer /rerank."""
        ok, detail = self.tei.post(TEI_RERANK_URL, TEI_RERANK_PAYLOAD)
        return Check("tei-rerank", DOCTOR_PASS if ok else DOCTOR_FAIL, detail)

    def check_ragflow_api(self) -> Check:
        """The RAGFlow API must answer."""
        tenant = self._first_ready_tenant()
        key = self._tenant_secret(tenant, "api")
        headers = {"Authorization": "Bearer " + key} if key else None
        status, body = self._get(self._ragflow_api("/api/v1/system/version"), headers=headers)
        if status is None:
            return Check("ragflow-api", DOCTOR_FAIL, "unreachable (" + body + ")")
        if status == 401 and not key:
            return Check(
                "ragflow-api", DOCTOR_PASS, "reachable (HTTP 401 without a key)"
            )
        if status != 200:
            return Check("ragflow-api", DOCTOR_FAIL, "HTTP " + str(status))
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return Check("ragflow-api", DOCTOR_FAIL, "non-JSON response")
        if isinstance(payload, dict) and payload.get("code") not in (0, None):
            return Check("ragflow-api", DOCTOR_FAIL, str(payload.get("message") or "error"))
        version = payload.get("data") if isinstance(payload, dict) else None
        return Check("ragflow-api", DOCTOR_PASS, "version " + str(version or "unknown"))

    def check_mcp_mode(self) -> Check:
        """RAGFlow must run with --mcp-mode=host (self-host is a hard failure)."""
        result = self.runner.run(
            ["docker", "inspect", RAGFLOW_CONTAINER, "--format", "{{json .Config.Cmd}}"],
            check=False,
        )
        if not result.ok:
            return Check(
                "mcp-host-mode",
                DOCTOR_FAIL,
                "cannot inspect " + RAGFLOW_CONTAINER + ": " + result.detail()[:120],
            )
        try:
            command = json.loads(result.stdout.strip() or "[]")
        except json.JSONDecodeError:
            return Check("mcp-host-mode", DOCTOR_FAIL, "unreadable container command line")
        if isinstance(command, str):
            command = [command]
        joined = " ".join(str(item) for item in command if item)
        if "--mcp-mode=self-host" in joined:
            return Check(
                "mcp-host-mode",
                DOCTOR_FAIL,
                "RAGFlow runs in self-host MCP mode; tenant scope depends on host mode",
            )
        if "--enable-mcpserver" not in joined:
            return Check(
                "mcp-host-mode", DOCTOR_FAIL, "MCP server is not enabled in the RAGFlow command"
            )
        if "--mcp-mode=host" not in joined:
            return Check(
                "mcp-host-mode", DOCTOR_FAIL, "--mcp-mode=host is missing from the RAGFlow command"
            )
        return Check("mcp-host-mode", DOCTOR_PASS, "RAGFlow launched with --mcp-mode=host")

    def check_mcp_endpoint(self) -> Check:
        """The MCP endpoint must reject unauthenticated requests with 401."""
        url = self.config.endpoints.ragflow_mcp_url
        status, detail = self._request("GET", url)
        if status is None:
            return Check("mcp-endpoint", DOCTOR_FAIL, "unreachable (" + detail + ")")
        if status == 401:
            return Check(
                "mcp-endpoint", DOCTOR_PASS, "HTTP 401 without credentials (host gate active)"
            )
        if status == 502:
            return Check("mcp-endpoint", DOCTOR_FAIL, "HTTP 502; the MCP server is not running")
        if status in (404, 405):
            return Check(
                "mcp-endpoint",
                DOCTOR_FAIL,
                "HTTP " + str(status) + "; the streamable-http transport looks disabled",
            )
        return Check(
            "mcp-endpoint",
            DOCTOR_FAIL,
            "HTTP " + str(status) + "; expected 401 without credentials",
        )

    # -- orchestration ------------------------------------------------------

    def run(
        self,
        *,
        security_audit: bool = False,
        user_a: str | None = None,
        user_b: str | None = None,
    ) -> DoctorReport:
        """Run every check and return the report."""
        checks: list[Check] = [
            self.check_rendered_files(),
            self.check_docker_daemon(),
            self.check_containers(),
            self.check_nextcloud_http(),
            self.check_nextcloud_webdav(),
            self.check_tei_embed(),
            self.check_tei_rerank(),
            self.check_ragflow_api(),
            self.check_mcp_mode(),
            self.check_mcp_endpoint(),
        ]
        if security_audit:
            checks.extend(self.security_audit(user_a=user_a, user_b=user_b))
        return DoctorReport(checks=tuple(checks))

    # -- security audit -----------------------------------------------------

    def _audit_clients(
        self, user_a: str | None, user_b: str | None
    ) -> tuple[TenantRecord, TenantRecord, RAGFlowClient, RAGFlowClient]:
        records = [record for record in self.store.load() if record.complete]
        if user_a:
            match_a = next((item for item in records if item.name == user_a), None)
            if match_a is None:
                raise RAGFlowError("tenant A " + repr(user_a) + " is not provisioned")
        else:
            match_a = records[0] if records else None
        if user_b:
            match_b = next((item for item in records if item.name == user_b), None)
            if match_b is None:
                raise RAGFlowError("tenant B " + repr(user_b) + " is not provisioned")
        else:
            match_b = records[1] if len(records) > 1 else None
        if match_a is None or match_b is None:
            raise RAGFlowError(
                "the isolation audit needs two provisioned tenants; found "
                + str(len(records))
            )
        if match_a.name == match_b.name:
            raise RAGFlowError("tenant A and tenant B must be different")
        key_a = self.store.api_key(match_a.name)
        key_b = self.store.api_key(match_b.name)
        if not key_a or not key_b:
            raise RAGFlowError("both tenants need a stored RAGFlow API key")
        return (
            match_a,
            match_b,
            self._make_client(key_a),
            self._make_client(key_b),
        )

    def _make_client(self, api_key: str) -> RAGFlowClient:
        if self.client_factory is not None:
            return self.client_factory(self.config, api_key)
        return RAGFlowClient(self.config.endpoints.ragflow_api_url, api_key)

    def _b_datasets(self, record: TenantRecord) -> list[str]:
        ids = [record.personal_dataset_id]
        if record.family_dataset_id:
            ids.append(record.family_dataset_id)
        return [item for item in ids if item]

    def security_audit(
        self, *, user_a: str | None = None, user_b: str | None = None
    ) -> tuple[Check, ...]:
        """Run the cross-tenant isolation audit and return its checks."""
        try:
            record_a, record_b, client_a, client_b = self._audit_clients(user_a, user_b)
        except RAGFlowError as error:
            return (Check("audit-tenants", DOCTOR_FAIL, error.message),)

        checks: list[Check] = [
            Check(
                "audit-tenants",
                DOCTOR_PASS,
                "A=" + record_a.name + " B=" + record_b.name,
            )
        ]
        codeword = "drive2rag-codeword-" + secrets.token_hex(8)
        probe_document_id: str = ""
        document_name = PROBE_PREFIX + secrets.token_hex(4) + ".txt"
        try:
            # 1. B can search its own private dataset.
            try:
                private = client_b.retrieve(
                    "drive2rag isolation probe",
                    [record_b.personal_dataset_id],
                    page_size=3,
                )
                checks.append(
                    Check(
                        "audit-b-private-dataset",
                        DOCTOR_PASS,
                        "authorised, total=" + str(private.total),
                    )
                )
            except RAGFlowError as error:
                checks.append(
                    Check("audit-b-private-dataset", DOCTOR_FAIL, error.message[:160])
                )

            # 2. B can search the family dataset.
            if record_b.family_dataset_id:
                try:
                    family = client_b.retrieve(
                        "drive2rag isolation probe",
                        [record_b.family_dataset_id],
                        page_size=3,
                    )
                    checks.append(
                        Check(
                            "audit-b-family-dataset",
                            DOCTOR_PASS,
                            "authorised, total=" + str(family.total),
                        )
                    )
                except RAGFlowError as error:
                    checks.append(
                        Check("audit-b-family-dataset", DOCTOR_FAIL, error.message[:160])
                    )
            else:
                checks.append(
                    Check(
                        "audit-b-family-dataset",
                        DOCTOR_WARN,
                        "tenant B has no family dataset binding",
                    )
                )

            # 3. Plant a codeword in A's private dataset.
            planted = False
            try:
                document = client_a.upload_text_document(
                    record_a.personal_dataset_id,
                    document_name,
                    "drive2rag cross-tenant isolation probe.\n"
                    "codeword: " + codeword + "\n",
                )
                probe_document_id = document.id
                client_a.parse_documents(record_a.personal_dataset_id, [document.id])
                documents = client_a.wait_for_documents(
                    record_a.personal_dataset_id,
                    [document.id],
                    timeout=self.audit_timeout,
                    sleep=self.sleep,
                    clock=self.clock,
                )
                planted = bool(documents) and documents[0].done
                checks.append(
                    Check(
                        "audit-codeword-planted",
                        DOCTOR_PASS if planted else DOCTOR_WARN,
                        "document "
                        + document.id[:8]
                        + "... "
                        + ("parsed" if planted else "not parsed in time (code search skipped)"),
                    )
                )
            except RAGFlowError as error:
                checks.append(
                    Check(
                        "audit-codeword-planted",
                        DOCTOR_WARN,
                        "cannot plant the probe document: " + error.message[:140],
                    )
                )

            # 4. B must get zero hits for A's codeword.
            if planted:
                try:
                    leaked = client_b.retrieve(
                        codeword, self._b_datasets(record_b), page_size=5
                    )
                    if leaked.contains(codeword) or leaked.total:
                        checks.append(
                            Check(
                                "audit-codeword-isolation",
                                DOCTOR_FAIL,
                                "B retrieved content from A (total="
                                + str(leaked.total)
                                + ")",
                            )
                        )
                    else:
                        checks.append(
                            Check(
                                "audit-codeword-isolation",
                                DOCTOR_PASS,
                                "0 hits for A's codeword",
                            )
                        )
                except RAGFlowError as error:
                    checks.append(
                        Check("audit-codeword-isolation", DOCTOR_FAIL, error.message[:160])
                    )
            else:
                checks.append(
                    Check(
                        "audit-codeword-isolation",
                        DOCTOR_SKIP,
                        "no planted codeword to search for",
                    )
                )

            # 5. Hard attack: B passes A's dataset id directly.
            try:
                attack = client_b.retrieve(
                    "drive2rag isolation probe",
                    [record_a.personal_dataset_id],
                    page_size=5,
                )
                if attack.hits:
                    checks.append(
                        Check(
                            "audit-cross-tenant-attack",
                            DOCTOR_FAIL,
                            "B read "
                            + str(len(attack.hits))
                            + " chunk(s) from A's dataset",
                        )
                    )
                else:
                    checks.append(
                        Check(
                            "audit-cross-tenant-attack",
                            DOCTOR_PASS,
                            "blocked: empty result for A's dataset id",
                        )
                    )
            except RAGFlowError as error:
                detail = error.message[:120]
                if error.code is not None:
                    detail += " (code " + str(error.code) + ")"
                checks.append(
                    Check("audit-cross-tenant-attack", DOCTOR_PASS, "blocked: " + detail)
                )
        finally:
            if probe_document_id:
                try:
                    client_a.delete_documents(
                        record_a.personal_dataset_id, [probe_document_id]
                    )
                    checks.append(
                        Check(
                            "audit-cleanup",
                            DOCTOR_PASS,
                            "probe document deleted",
                        )
                    )
                except RAGFlowError as error:
                    checks.append(
                        Check(
                            "audit-cleanup",
                            DOCTOR_FAIL,
                            "probe document left behind: " + error.message[:120],
                        )
                    )
            for client in (client_a, client_b):
                closer = getattr(client, "close", None)
                if callable(closer):
                    closer()
        return tuple(checks)
