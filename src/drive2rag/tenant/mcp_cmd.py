"""The 'drive2rag mcp-config' command: ready-to-paste MCP snippets.

The default output never contains a real credential. Every client gets a
placeholder that the client expands when it starts:

* generic / antigravity / claude / cursor - the literal placeholder
  ${RAGFLOW_API_KEY}
* dsh - a DSH credential template, ${credential:RAGFLOW_<NAME>_API_KEY}

Only an explicit --inline-token swaps in the real key, and only then does the
snippet contain a secret. The snippet is printed to stdout by the CLI, so an
inline run is the user's deliberate choice.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass

from drive2rag.config import Drive2RagConfig
from drive2rag.tenant.state import (
    TenantStore,
    api_key_env,
    tenant_env_suffix,
)

__all__ = [
    "CLIENTS",
    "DEFAULT_PLACEHOLDER",
    "McpConfigError",
    "McpSnippet",
    "build_mcp_snippet",
    "credential_placeholder",
    "resolve_inline_token",
    "server_name",
]

#: Client formats the command can render.
CLIENTS = ("antigravity", "claude", "cursor", "dsh", "generic")

#: Placeholder used by every client that reads plain environment variables.
DEFAULT_PLACEHOLDER = "${RAGFLOW_API_KEY}"


class McpConfigError(RuntimeError):
    """Raised when a snippet cannot be rendered."""


@dataclass(frozen=True)
class McpSnippet:
    """One rendered MCP client configuration fragment."""

    client: str
    server_name: str
    text: str


def server_name(tenant: str) -> str:
    """Return the MCP server key for one tenant."""
    return "ragflow-" + str(tenant).strip().lower()


def credential_placeholder(tenant: str) -> str:
    """Return the DSH credential template for one tenant."""
    return (
        "${credential:RAGFLOW_"
        + tenant_env_suffix(tenant)
        + "_API_KEY}"
    )


def resolve_inline_token(
    tenant: str,
    *,
    token: str | None = None,
    store: TenantStore | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Return the real API key for --inline-token, or raise a clear error."""
    if token and str(token).strip():
        return str(token).strip()
    if store is not None:
        stored = store.api_key(tenant)
        if stored:
            return stored
    source = environ if environ is not None else os.environ
    for key in (api_key_env(tenant), "RAGFLOW_USER_API_KEY"):
        value = source.get(key)
        if value:
            return str(value).strip()
    raise McpConfigError(
        "no RAGFlow API key available for "
        + str(tenant)
        + ": pass --ragflow-api-key, export "
        + api_key_env(tenant)
        + ", or run 'drive2rag user add "
        + str(tenant)
        + "' first"
    )


def _headers_block(tenant: str, *, inline_token: bool, token: str | None) -> str:
    """Return the Authorization header value."""
    if inline_token:
        if not token:
            raise McpConfigError("inline token requested but no token was resolved")
        return "Bearer " + token
    return "Bearer " + DEFAULT_PLACEHOLDER


def _json_snippet(
    *, server: str, url: str, authorization: str, server_url_key: str, transport: str | None
) -> str:
    server_block = {server_url_key: url, "headers": {"Authorization": authorization}}
    if transport:
        server_block = {"type": transport, **server_block}
    return json.dumps({"mcpServers": {server: server_block}}, indent=2) + "\n"


def _yaml_snippet(*, server: str, url: str, authorization: str) -> str:
    """Render the DSH cordis.patch.yml insert block."""
    lines = [
        "# drive2rag: paste this block into your DSH profile cordis.patch.yml.",
        "- insert:",
        "    - id: mcp-" + server,
        "      name: '@deepseek-ai/dsh-mcp-client'",
        "      config:",
        "        serverName: " + server,
        "        transport: streamable-http",
        "        url: '" + url + "'",
        "        headers:",
        "          Authorization: '" + authorization + "'",
        "        expandTemplates: true",
        "        toolCallTimeoutMs: 60000",
        "        startupTimeoutMs: 30000",
        "        closeTimeoutMs: 5000",
        "        failOnStartupError: false",
        "        reconnect:",
        "          enabled: true",
        "          initialDelayMs: 500",
        "          maxDelayMs: 30000",
        "          maxAttempts: 10",
    ]
    return "\n".join(lines) + "\n"


def build_mcp_snippet(
    config: Drive2RagConfig,
    tenant: str,
    *,
    client: str = "generic",
    inline_token: bool = False,
    token: str | None = None,
    store: TenantStore | None = None,
    environ: Mapping[str, str] | None = None,
) -> McpSnippet:
    """Render an MCP configuration fragment for one tenant and one client."""
    wanted = str(client or "generic").strip().lower()
    if wanted not in CLIENTS:
        raise McpConfigError(
            "unknown client " + repr(client) + ", expected one of: " + ", ".join(CLIENTS)
        )
    name = str(tenant).strip().lower()
    if not name:
        raise McpConfigError("a tenant name is required")
    url = str(config.endpoints.ragflow_mcp_url)
    server = server_name(name)

    if inline_token:
        real_token = resolve_inline_token(
            name, token=token, store=store, environ=environ
        )
        authorization = "Bearer " + real_token
    elif wanted == "dsh":
        authorization = "Bearer " + credential_placeholder(name)
    else:
        authorization = "Bearer " + DEFAULT_PLACEHOLDER

    if wanted == "antigravity":
        text = _json_snippet(
            server=server,
            url=url,
            authorization=authorization,
            server_url_key="serverUrl",
            transport="streamable-http",
        )
    elif wanted == "claude":
        text = _json_snippet(
            server=server,
            url=url,
            authorization=authorization,
            server_url_key="url",
            transport="http",
        )
    elif wanted == "cursor":
        text = _json_snippet(
            server=server,
            url=url,
            authorization=authorization,
            server_url_key="url",
            transport=None,
        )
    elif wanted == "dsh":
        text = _yaml_snippet(server=server, url=url, authorization=authorization)
    else:
        text = _json_snippet(
            server=server,
            url=url,
            authorization=authorization,
            server_url_key="url",
            transport="streamable-http",
        )
    return McpSnippet(client=wanted, server_name=server, text=text)
