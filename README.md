# drive2rag

`drive2rag` is an opinionated glue CLI that turns a self-hosted **Nextcloud + RAGFlow**
stack into an agent-ready knowledge base.

**Retrieval only. No Chat LLM.**

`drive2rag` never configures, proxies or calls a chat model. It stands up the storage and
retrieval plumbing - document sync, embedding, reranking, hybrid search and an MCP
endpoint - and leaves all reasoning and generation to the agent that talks to it.

---

## What it is

- A **declarative bootstrap**: one config file describes the stack; `drive2rag` renders
  locked-down compose files, a `.env` with generated credentials and an Elasticsearch
  heap that does not eat the host.
- A **multi-tenant provisioning tool**: create a Nextcloud account, grant quota, share a
  family folder, create a private RAGFlow dataset, bind an internal WebDAV connector and
  export a ready-to-paste MCP snippet - all from the CLI.
- A **guardrail harness**: `drive2rag doctor` checks that retrieval is actually isolated
  between tenants and that the stack is not silently degrading.

## What it is not

- Not a chatbot, not a RAG "assistant" and not a chat-completions wrapper.
- Not a fork of RAGFlow or Nextcloud: it orchestrates the upstream images and uses only
  their public APIs. `drive2rag` never touches a service's private database.
- Not a hosted service: everything runs on hardware you control.

---

## Architecture

```text
               +------------------+          +----------------------+
  agent  ---- MCP / HTTP ---->    RAGFlow    <--- WebDAV -->  Nextcloud
 (any LLM)     :9382 / :9380   (retrieval)      (internal)     (storage)
                                   |  |  |
                  +----------------+  |  +----------------+
                  |                   |                   |
            Elasticsearch        bge-m3 embed        bge-reranker-v2-m3
            (hybrid search)        (local)              (local)

  no chat model anywhere in this picture
```

Two stacks, one Docker network: Nextcloud owns the network and the files, RAGFlow joins
it as an `external` network so the WebDAV connector can read documents over the internal
bridge without exposing anything to the internet.

## Configuration contract

The single source of truth is `src/drive2rag/config.py`. Both halves of the project import
the same frozen dataclasses; no module keeps a private schema.

| File | Purpose |
|---|---|
| `drive2rag.yaml` | Stack layout, ports, compute profile, model names, sync excludes (git-ignored) |
| `.env` | Generated credentials, written with `0600` permissions, never echoed in plaintext (git-ignored) |
| `drive2rag.example.yaml` | Committed, secret-free reference copy of every supported key |

## Module ownership

`drive2rag` is built by two maintainers with disjoint write scopes. The split is deliberately
mechanical so that both halves can land in parallel without conflicts.

| Owner | Scope | Modules | Responsibility |
|---|---|---|---|
| **chen** (`@tubigbe`) | **Part 1 - stack and infra** | `src/drive2rag/infra/`, `scripts/` | `init`, `up`, `down`, `status`, `prep-docker`; compose templates, CPU/GPU compute profiles, Docker data-root migration, secret-scan gate |
| **gu** (`@keziamarche`) | **Part 2 - tenant and guardrails** | `src/drive2rag/tenant/` | `user add/remove`, `mcp-config`, `doctor`; Nextcloud `occ` adapter, RAGFlow `/api/v1` client, WebDAV connector binding, cross-tenant isolation tests |

Both parts read `config.py`; neither may change it without agreement from the other.

## CLI overview

| Command | Milestone | What it does |
|---|---|---|
| `drive2rag init` | 1 | Render compose files, generate `.env` credentials, prepare the data directory |
| `drive2rag up` | 1 | Preflight the host, start Nextcloud then RAGFlow, wait for health |
| `drive2rag down` | 1 | Stop the stacks without deleting data |
| `drive2rag status` | 1 | Container health, ports, model backend and sync state |
| `drive2rag prep-docker` | 1 | Move the Docker (and containerd) data root, with `--dry-run` |
| `drive2rag user add <name>` | 2 | Create account, share folder, create dataset, bind WebDAV connector |
| `drive2rag user remove <name>` | 2 | Cleanly off-board a tenant |
| `drive2rag mcp-config <name>` | 2 | Print an MCP snippet for a client, credentials as placeholders by default |
| `drive2rag doctor` | 2 | Health checks plus cross-tenant isolation audit |

Milestone 0 ships the package skeleton, the frozen config contract and the CLI shell;
every command above is registered and exits with a clear "not implemented yet" message
until its milestone lands.

## Install

```console
uv tool install drive2rag        # or: uv pip install drive2rag , pipx install drive2rag
drive2rag --version
```

Requires Python 3.11 or newer and Docker with Compose v2 on the host that runs the stack.

## Quick start

```console
drive2rag init                     # writes drive2rag.yaml, .env and the compose files
drive2rag up                       # preflight, start, wait for health
drive2rag user add alice           # Part 2: tenant, dataset, WebDAV connector
drive2rag mcp-config alice --client generic
drive2rag doctor
```

## Security posture

- Host ports bind to `127.0.0.1` only; publishing to the internet is left to the operator
  (reverse proxy, VPN or mesh network of their choosing).
- Generated secrets stay in `.env` with restrictive permissions and are never printed in
  clear text; `mcp-config` emits environment-variable placeholders unless explicitly asked
  to inline a token.
- The repository is scanned by `scripts/secret_scan.py` before publishing; it must stay
  clean of personal hostnames, private addresses, real credentials and personal data.
- No Chat LLM: there is no model configuration in the stack beyond the embedding and
  reranking models that run locally.

## Status

Milestone 0 - package skeleton and frozen shared contract. Part 1 and Part 2 are being
implemented on separate branches by their respective maintainers.

## License

MIT. See `LICENSE`.
