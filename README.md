# drive2rag

`drive2rag` is an opinionated glue CLI that turns a self-hosted **Nextcloud + RAGFlow**
stack into an agent-ready, retrieval-only knowledge base.

**Retrieval only. No Chat LLM.**

`drive2rag` never configures, proxies or calls a chat model. It stands up the storage and
retrieval plumbing - document sync, embedding, reranking, hybrid search and an MCP
endpoint - and leaves all reasoning and generation to the agent that talks to it.

---

## What it is

- A **declarative bootstrap**: one config file describes the stack; `drive2rag` renders
  locked-down compose files, a `.env` with generated credentials and an Elasticsearch
  heap that does not eat the host.
- A **multi-tenant provisioning tool**: one `user add` creates the Nextcloud account,
  sets the quota, joins the family group, issues a dedicated WebDAV app password,
  creates the private RAGFlow dataset, binds an internal WebDAV connector and
  prepares the shared family dataset.
- A **guardrail harness**: `drive2rag doctor --security-audit` proves that retrieval is
  actually isolated between tenants, including a live cross-tenant attack attempt.

## What it is not

- Not a chatbot, not a RAG "assistant" and not a chat-completions wrapper.
- Not a fork of RAGFlow or Nextcloud: it orchestrates the upstream images and uses only
  their public APIs. `drive2rag` never opens a service's private database.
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

## Requirements

| Requirement | Notes |
|---|---|
| Python 3.11+ | `uv tool install drive2rag` handles the runtime for you |
| Docker Engine 24+ with Compose v2 | the host that runs the stacks; Docker Desktop works too |
| 8 GB RAM (CPU profile) | Nextcloud + PostgreSQL + Elasticsearch + RAGFlow + MySQL/MinIO |
| 16 GB RAM and an NVIDIA GPU (optional) | only for the `nvidia-turing` / `nvidia-cuda` profiles |
| Free ports `8880`, `9380`, `9382` | all bound to `127.0.0.1` only |

## Install

```console
uv tool install drive2rag          # or: pipx install drive2rag
drive2rag --version
```

From a checkout:

```console
uv sync --group dev
uv run drive2rag --help
```

## Quick start

```console
drive2rag init --profile cpu       # 1. render compose files, .env, data dir
drive2rag up                       # 2. preflight, start Nextcloud, tune it, start RAGFlow
drive2rag user add alice           # 3. provision the first member
drive2rag mcp-config alice         # 4. print the MCP snippet for an agent
drive2rag doctor --security-audit  # 5. verify the stack and tenant isolation
```

### 1. `drive2rag init`

Renders a self-contained working directory. The generated `.env` is the only place that
holds credentials: it is written with mode `0600` and the CLI never echoes its values.

```text
drive2rag.yaml                  # stack layout, ports and compute profile
.env                            # generated 64-character secrets (git-ignored)
.env.example                    # placeholders only, safe to commit
nextcloud/compose.yaml          # Nextcloud + PostgreSQL + Redis + cron
ragflow/compose.yaml            # RAGFlow + Elasticsearch + MySQL + MinIO + Valkey + TEI
ragflow/service_conf.yaml.template
ragflow/init.sql
./drive2rag-data/              # bind-mounted volumes for both stacks
```

### 2. `drive2rag up`

Checks Docker, `vm.max_map_count`, disk headroom and the rendered files, starts the
Nextcloud stack, waits for `status.php`, applies the production `occ` tuning, creates the
`family` group and the `/FamilyShared` share, then starts the RAGFlow stack and waits for
health. RAGFlow always boots with `--mcp-mode=host`, which is what makes the API key
decide tenant scope.

### 3. `drive2rag user add <name>`

One command provisions a member end to end:

1. **Nextcloud** - `occ user:add` (in the `family` group, password passed through the
   process environment, never argv), quota set and read back, a dedicated
   `drive2rag-webdav` app password issued, `/Personal` created and `/FamilyShared`
   verified over WebDAV.
2. **RAGFlow datasets** - `<name>_personal` with `permission="me"` and
   `family_shared` with `permission="team"`. Both are created through the official
   `/api/v1/datasets` API with all four chat-LLM features pinned off
   (`auto_keywords=0`, `auto_questions=0`, `raptor.use_raptor=false`,
   `graphrag.use_graphrag=false`).
3. **WebDAV connectors** - bound to the internal URL
   `http://nextcloud/remote.php/dav/files/<name>` (the RAGFlow container joins the
   Nextcloud network, so a public or overlay URL cannot work), with
   `sync_deleted_files=true`, the configured `excluded_paths` (`/Pictures/`,
   `/AgentHistory/`) and the documented schedule units (refresh/prune in minutes,
   timeout in seconds). Every connector is proven with `/connectors/{id}/test`
   before it is bound.
4. **State** - identifiers go to `.drive2rag/tenants.json`; secrets go to `.env` as
   `RAGFLOW_<NAME>_API_KEY`, `NEXTCLOUD_<NAME>_APP_PASSWORD` and
   `NEXTCLOUD_<NAME>_LOGIN_PASSWORD`. Nothing sensitive is printed.

RAGFlow has no public API that creates a tenant account or signs an API key, so that one
step stays manual (and `drive2rag` never touches the database):

```console
# 1. open the RAGFlow web UI, register one account for the member
# 2. Settings -> API Keys -> create a key
drive2rag user add alice --ragflow-api-key <key>
# or: export RAGFLOW_USER_API_KEY=<key> && drive2rag user add alice
```

Useful options: `--quota 20G`, `--display-name`, `--email`, `--no-family-dataset`.
Re-running a partially failed `user add` resumes instead of duplicating.

### 4. `drive2rag mcp-config <name> --client <client>`

Prints a ready-to-paste MCP server fragment. The default output contains **no
credential**: clients expand a placeholder at startup.

| Client | Format | Default credential |
|---|---|---|
| `generic` | JSON (`mcpServers`) | `${RAGFLOW_API_KEY}` |
| `antigravity` | JSON (`serverUrl` + headers) | `${RAGFLOW_API_KEY}` |
| `claude` | JSON `.mcp.json` (`type: http`) | `${RAGFLOW_API_KEY}` |
| `cursor` | JSON (`url` + headers) | `${RAGFLOW_API_KEY}` |
| `dsh` | YAML insert block for `cordis.patch.yml` | `${credential:RAGFLOW_<NAME>_API_KEY}` |

Only an explicit `--inline-token` writes the real key into the snippet (taken from
`--ragflow-api-key` or the stored `.env` value). It is never the default, because these
snippets tend to end up in dotfiles and repositories. The API key is the only thing that
decides what a member can see.

### 5. `drive2rag doctor [--security-audit]`

Infrastructure checks:

| Check | What it proves |
|---|---|
| `rendered-files` | compose files and `.env` exist |
| `docker-daemon` / `containers` | Docker is reachable and all 11 containers are running |
| `nextcloud-http` | `status.php` returns 200 with `installed=true` |
| `nextcloud-webdav` | WebDAV answers; with a tenant credential, its home is readable (207) |
| `tei-embed` / `tei-rerank` | `/embed` and `/rerank` answer from inside the network, with latency |
| `ragflow-api` | the RAGFlow API answers (and the key is accepted when one is stored) |
| `mcp-host-mode` | **hard gate**: RAGFlow must run with `--mcp-mode=host`; `self-host` is a FAIL |
| `mcp-endpoint` | an unauthenticated MCP request is rejected with 401 |

`--security-audit` needs two provisioned tenants and performs a real attack:

1. B searches its own private dataset and the family dataset - must be authorised;
2. A plants a document with a random codeword in its private dataset;
3. B searches for that codeword - must return **zero** hits;
4. B passes **A's dataset id** to `/api/v1/retrieval` - a business error or an empty
   result is a PASS, any chunk is a FAIL;
5. the probe document is deleted again, always.

Exit code is 0 only when no check failed.

### 6. `drive2rag user remove <name>`

Stops the flow without destroying evidence: connectors are unbound and deleted, the
Nextcloud account is disabled, and the tenant's secrets and state are removed. Add
`--purge-data` to also delete the private dataset and the Nextcloud account itself; the
shared `family_shared` dataset is deliberately kept because other members depend on it.
`--yes` skips the final confirmation.

## Compute profiles

| Profile | Embedding / reranking image | Memory | Notes |
|---|---|---|---|
| `cpu` | `infiniflow/text-embeddings-inference:cpu-1.8` | `6g` | runs without a GPU, `embedding_batch_size=2` |
| `nvidia-turing` | `ghcr.io/huggingface/text-embeddings-inference:turing-1.8` | `4g` | `--dtype float16`, nvidia device reservation, batch size 8 |
| `nvidia-cuda` | `ghcr.io/huggingface/text-embeddings-inference:1.8` | `4g` | same, overridable with `TEI_CUDA_IMAGE` |

Every image tag is pinned to an exact release that was verified on a real host; the
renderer fails closed if a floating tag (for example `:latest`) ever appears.

```console
drive2rag prep-docker --dry-run    # inspect the Docker + containerd data roots
drive2rag prep-docker --apply      # move both roots to a larger volume (resumable)
drive2rag status --json            # container health, ports, model backend
drive2rag down                     # stop both stacks, keep the data
```

## Configuration contract

The single source of truth is `src/drive2rag/config.py`. Both halves of the project import
the same frozen dataclasses; no module keeps a private schema.

| File | Purpose |
|---|---|
| `drive2rag.yaml` | Stack layout, ports, compute profile, model names, sync excludes (git-ignored) |
| `.env` | Generated credentials plus per-tenant keys, written with `0600`, never echoed (git-ignored) |
| `.drive2rag/tenants.json` | Tenant identifiers only: Nextcloud uid, dataset and connector ids, quota, stage |
| `drive2rag.example.yaml` | Committed, secret-free reference copy of every supported key |

## Security model

- **Loopback only**: every published port is bound to `127.0.0.1`; the renderer asserts it.
- **No chat model**: the generated stacks contain no chat LLM configuration at all.
- **No private data paths**: Part 2 uses `occ` and the official RAGFlow `/api/v1` API only.
  It never reads MySQL, never imports a database driver and never shells in to mutate data.
- **Host-mode MCP**: `--mcp-mode=host` makes the per-member API key the tenant boundary;
  `doctor` fails the stack if it ever starts in `self-host` mode.
- **Credential hygiene**: `occ` receives passwords through the process environment only,
  webhook secrets live in `.env` (0600), connector responses are stripped of credentials
  before they are returned, and no command prints a password or an API key.
- **Secret gate**: `scripts/secret_scan.py . --git-history` runs in CI and rejects
  personal domains, private IP ranges, real account names, API keys and private keys.

## Development

```console
uv sync --group dev
uv run pytest -q                                  # offline: no Docker, no network
uv run python scripts/validate_compose.py         # render + docker compose config
uv run python scripts/secret_scan.py . --git-history
```

The suite is fully offline: `occ` is a fake runner, RAGFlow is an
`httpx.MockTransport`, WebDAV is a stub. CI additionally renders the CPU, Turing and
CUDA stacks and validates them with a real `docker compose config --quiet`.

## Module ownership

| Owner | Scope | Modules |
|---|---|---|
| **chen** (`@tubigbe`) | Part 1 - stack and infra: `init`, `up`, `down`, `status`, `prep-docker`, compose templates, compute profiles, Docker data-root migration, secret-scan gate | `src/drive2rag/infra/`, `scripts/` |
| **gu** (`@keziamarche`) | Part 2 - tenant and guardrails: `user add/remove`, `mcp-config`, `doctor`, Nextcloud `occ` adapter, RAGFlow `/api/v1` client, WebDAV binding, isolation audit | `src/drive2rag/tenant/` |

Both parts read `config.py`; neither may change it without agreement from the other.

## License

MIT - see [LICENSE](LICENSE).

## Maintainers

`drive2rag` is built by two maintainers with disjoint write scopes, which is why the
infrastructure half and the tenant half can land in parallel without conflicts.

- **[@keziamarche](https://github.com/keziamarche)** - architecture, Part 2 (tenant,
  MCP export, guardrails)
- **[@tubigbe](https://github.com/tubigbe)** - Part 1 (stack orchestration, compute
  profiles, Docker migration, CI gates)

Thank you both: this project exists because two people split the work cleanly and
reviewed each other's half.
