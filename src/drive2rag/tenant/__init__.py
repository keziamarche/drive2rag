"""Multi-tenant provisioning, MCP export and cross-tenant guardrails.

This package is Part 2 of drive2rag. It owns everything that happens after the
two stacks are healthy:

* :mod:`drive2rag.tenant.nextcloud_occ` - create, quota, group, app-password,
  disable and delete members through the official occ interface, plus the small
  WebDAV surface needed to create and verify member folders.
* :mod:`drive2rag.tenant.ragflow_api` - a client for the official RAGFlow
  /api/v1 REST API only. It never connects to the RAGFlow MySQL database.
* :mod:`drive2rag.tenant.state` - the tenant state file (no secrets) and the
  per-tenant secrets that live in the generated .env file (mode 0600).
* :mod:`drive2rag.tenant.user_cmd` - `user add` / `user remove`.
* :mod:`drive2rag.tenant.mcp_cmd` - `mcp-config` snippets per client.
* :mod:`drive2rag.tenant.doctor_cmd` - health checks and the cross-tenant
  isolation audit.

Everything is injectable (command runner, HTTP transport, client factory), so
the whole package is unit-testable offline without Docker, Nextcloud or RAGFlow.
"""

from __future__ import annotations

__all__ = ["__version__"]

#: Part 2 version marker, kept separate from the package version.
__version__ = "0.1.0"
