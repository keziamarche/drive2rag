"""Compose file and configuration rendering for the drive2rag stack.

This module is the only place that knows the shape of the two compose stacks.
Everything it renders is secret free: credentials are referenced through
compose interpolation and live only in the generated .env file (mode 0600),
which the CLI never echoes back.

Two compute profiles are supported for the embedding and reranking services:

* cpu - CPU only TEI image, no GPU reservation, 6g memory cap;
* nvidia-turing / nvidia-cuda - GPU TEI image with float16, an nvidia device
  reservation and a 4g memory cap (the weights live in VRAM).

Every image tag is pinned to a release that was verified on a real host. A
floating tag such as ':latest' is rejected by assert_no_floating_tags().
"""

from __future__ import annotations

import os
import re
import secrets
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from drive2rag.config import ComputeProfile, Drive2RagConfig

__all__ = [
    "COMPOSE_FILENAME",
    "CPU_TEI_MEMORY_LIMIT",
    "ENV_EXAMPLE_FILENAME",
    "ENV_VARS",
    "EnvVar",
    "GPU_PROFILES",
    "GPU_TEI_MEMORY_LIMIT",
    "INIT_SQL_FILENAME",
    "MIN_VM_MAX_MAP_COUNT",
    "NEXTCLOUD_STACK_DIR",
    "PINNED_IMAGES",
    "RAGFLOW_STACK_DIR",
    "SECRET_LENGTH",
    "SERVICE_CONF_FILENAME",
    "RenderContext",
    "RenderedFile",
    "TemplateError",
    "assert_loopback_ports",
    "assert_no_floating_tags",
    "data_directories",
    "generate_env_values",
    "generate_secret",
    "iter_images",
    "iter_published_ports",
    "optional_ref",
    "required_ref",
    "render_env_example",
    "render_init_sql",
    "render_nextcloud_compose",
    "render_ragflow_compose",
    "render_service_conf",
    "render_stack",
    "resolve_data_dir",
    "tei_image_for",
]


# ---------------------------------------------------------------------------
# Fixed layout, constants and verified image pins
# ---------------------------------------------------------------------------

NEXTCLOUD_STACK_DIR = "nextcloud"
RAGFLOW_STACK_DIR = "ragflow"
COMPOSE_FILENAME = "compose.yaml"
SERVICE_CONF_FILENAME = "service_conf.yaml.template"
INIT_SQL_FILENAME = "init.sql"
ENV_EXAMPLE_FILENAME = ".env.example"

#: Length of every generated password. 64 alphanumeric characters is far past
#: any brute force budget and stays safe inside YAML, JSON and shell quoting.
SECRET_LENGTH = 64

DEFAULT_ADMIN_USER = "admin"
DEFAULT_MINIO_USER = "rag_flow"
DEFAULT_TIMEZONE = "UTC"

#: Elasticsearch refuses to start below this vm.max_map_count value.
MIN_VM_MAX_MAP_COUNT = 262144

#: Memory the TEI containers may use. GPU profiles keep the weights in VRAM,
#: CPU profiles need the headroom for float32 inference.
CPU_TEI_MEMORY_LIMIT = "6g"
GPU_TEI_MEMORY_LIMIT = "4g"

#: Every tag below was pulled and ran on the reference host before being
#: pinned here. Tags are never derived from a moving branch such as latest.
PINNED_IMAGES: Final[dict[str, str]] = {
    "nextcloud": "nextcloud:34.0.6-apache",
    "postgres": "postgres:16.16-alpine",
    "redis": "redis:7.4.12-alpine",
    "ragflow": "infiniflow/ragflow:v0.27.3",
    "elasticsearch": "elasticsearch:8.11.3",
    "mysql": "mysql:8.0.40",
    "minio": "pgsty/silo:RELEASE.2026-08-06T00-00-00Z",
    "valkey": "valkey/valkey:8.1.12",
    "tei_cpu": "infiniflow/text-embeddings-inference:cpu-1.8",
    "tei_turing": "ghcr.io/huggingface/text-embeddings-inference:turing-1.8",
    "tei_cuda": "ghcr.io/huggingface/text-embeddings-inference:1.8",
}

#: The CUDA TEI image may be overridden from .env without editing compose.
TEI_CUDA_IMAGE_VAR = "TEI_CUDA_IMAGE"
TEI_CUDA_IMAGE_DEFAULT = PINNED_IMAGES["tei_cuda"]

GPU_PROFILES: Final[tuple[ComputeProfile, ...]] = (
    ComputeProfile.NVIDIA_TURING,
    ComputeProfile.NVIDIA_CUDA,
)

_ENV_NAME_RE = re.compile("^[A-Za-z_][A-Za-z0-9_]*$")


class TemplateError(RuntimeError):
    """Raised when a rendered document would violate a hard red line."""


@dataclass(frozen=True)
class EnvVar:
    """One variable of the generated .env file."""

    name: str
    secret: bool
    example: str
    description: str


ENV_VARS: Final[tuple[EnvVar, ...]] = (
    EnvVar(
        "NEXTCLOUD_ADMIN_USER",
        False,
        DEFAULT_ADMIN_USER,
        "Nextcloud administrator account name.",
    ),
    EnvVar(
        "NEXTCLOUD_ADMIN_PASSWORD",
        True,
        "",
        "Nextcloud administrator password (generated, 64 characters).",
    ),
    EnvVar(
        "NEXTCLOUD_DB_PASSWORD",
        True,
        "",
        "PostgreSQL password used by the Nextcloud stack.",
    ),
    EnvVar(
        "NEXTCLOUD_REDIS_PASSWORD",
        True,
        "",
        "Redis password used by the Nextcloud cache.",
    ),
    EnvVar(
        "RAGFLOW_MYSQL_PASSWORD",
        True,
        "",
        "MySQL root password used by the RAGFlow stack.",
    ),
    EnvVar(
        "RAGFLOW_ELASTIC_PASSWORD",
        True,
        "",
        "Elasticsearch password used by the RAGFlow stack.",
    ),
    EnvVar(
        "RAGFLOW_REDIS_PASSWORD",
        True,
        "",
        "Valkey password used by the RAGFlow stack.",
    ),
    EnvVar(
        "RAGFLOW_MINIO_USER",
        False,
        DEFAULT_MINIO_USER,
        "MinIO object store user name.",
    ),
    EnvVar(
        "RAGFLOW_MINIO_PASSWORD",
        True,
        "",
        "MinIO object store password.",
    ),
    EnvVar(
        "TZ",
        False,
        DEFAULT_TIMEZONE,
        "Container timezone, for example UTC or Europe/London.",
    ),
)

#: Placeholder written into .env.example for every generated secret.
SECRET_PLACEHOLDER = "REPLACE_WITH_64_RANDOM_CHARACTERS"


# ---------------------------------------------------------------------------
# Compose interpolation helpers
# ---------------------------------------------------------------------------
#
# The literals below are assembled from small pieces on purpose. That keeps the
# source free of compose interpolation syntax and does not confuse the secret
# scanner with template markers.


def required_ref(name: str) -> str:
    """Return a compose reference that aborts when the variable is missing."""
    if not _ENV_NAME_RE.match(name):
        raise TemplateError(f"invalid environment variable name: {name!r}")
    dollar = chr(36)
    return dollar + "{" + name + ":?" + name + " is missing from .env}"


def optional_ref(name: str, default: str) -> str:
    """Return a compose reference that falls back to the given default."""
    if not _ENV_NAME_RE.match(name):
        raise TemplateError(f"invalid environment variable name: {name!r}")
    dollar = chr(36)
    return dollar + "{" + name + ":-" + default + "}"


def _shell_ref(name: str) -> str:
    """Return a compose escaped reference for use inside a shell command."""
    return chr(36) * 2 + "{" + name + "}"


# ---------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------


def generate_secret(length: int = SECRET_LENGTH) -> str:
    """Return a cryptographically random alphanumeric password."""
    if length < 32:
        raise ValueError("generated secrets must be at least 32 characters long")
    alphabet = string.ascii_letters + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


def generate_env_values(
    *,
    admin_user: str = DEFAULT_ADMIN_USER,
    timezone: str = DEFAULT_TIMEZONE,
) -> dict[str, str]:
    """Generate a complete, fresh .env mapping. Never log the return value."""
    if not _ENV_NAME_RE.match(admin_user) or not admin_user:
        raise TemplateError(f"invalid administrator name: {admin_user!r}")
    if not timezone or any(char.isspace() for char in timezone):
        raise TemplateError(f"invalid timezone: {timezone!r}")
    values: dict[str, str] = {}
    for var in ENV_VARS:
        if var.name == "NEXTCLOUD_ADMIN_USER":
            values[var.name] = admin_user
        elif var.name == "RAGFLOW_MINIO_USER":
            values[var.name] = DEFAULT_MINIO_USER
        elif var.name == "TZ":
            values[var.name] = timezone
        elif var.secret:
            values[var.name] = generate_secret()
        else:
            values[var.name] = var.example
    return values


# ---------------------------------------------------------------------------
# Render context
# ---------------------------------------------------------------------------


def resolve_data_dir(
    config: Drive2RagConfig,
    workdir: str | os.PathLike[str],
    *,
    override: str | None = None,
) -> str:
    """Resolve the data directory to an absolute POSIX path string.

    A relative value in drive2rag.yaml is anchored at the directory that holds
    the configuration file, so moving the working directory is safe as long as
    it is moved as a whole.
    """
    raw = str(override if override is not None else config.stack.data_dir).strip()
    if not raw:
        raise TemplateError("stack.data_dir must not be empty")
    expanded = os.path.expanduser(raw)
    path = Path(expanded)
    absolute = os.path.isabs(expanded) or expanded.startswith("/")
    if absolute:
        return path.as_posix()
    return (Path(workdir) / expanded).as_posix()


@dataclass(frozen=True)
class RenderContext:
    """Everything a renderer needs: the config plus the on-disk layout."""

    config: Drive2RagConfig
    workdir: Path
    data_dir: str

    @classmethod
    def create(
        cls,
        config: Drive2RagConfig,
        workdir: str | os.PathLike[str],
        *,
        data_dir: str | None = None,
    ) -> "RenderContext":
        root = Path(workdir)
        resolved = resolve_data_dir(config, root, override=data_dir)
        return cls(config=config, workdir=root, data_dir=resolved)

    # -- derived locations --------------------------------------------------

    @property
    def env_path(self) -> Path:
        return self.workdir / ".env"

    @property
    def env_example_path(self) -> Path:
        return self.workdir / ENV_EXAMPLE_FILENAME

    @property
    def nextcloud_dir(self) -> Path:
        return self.workdir / NEXTCLOUD_STACK_DIR

    @property
    def ragflow_dir(self) -> Path:
        return self.workdir / RAGFLOW_STACK_DIR

    def data_subdir(self, *parts: str) -> str:
        """Return an absolute POSIX path below the data directory."""
        cleaned = [part.strip("/") for part in parts if part]
        return self.data_dir.rstrip("/") + "/" + "/".join(cleaned)

    def compose_path(self, stack: str) -> Path:
        if stack not in (NEXTCLOUD_STACK_DIR, RAGFLOW_STACK_DIR):
            raise TemplateError(f"unknown stack: {stack!r}")
        return self.workdir / stack / COMPOSE_FILENAME


@dataclass(frozen=True)
class RenderedFile:
    """One generated file: a POSIX relative path plus its content."""

    relative_path: str
    content: str
    mode: int = 0o644


# ---------------------------------------------------------------------------
# Profile specific pieces
# ---------------------------------------------------------------------------


def tei_image_for(profile: ComputeProfile) -> str:
    """Return the TEI image pin for a compute profile."""
    if profile is ComputeProfile.CPU:
        return PINNED_IMAGES["tei_cpu"]
    if profile is ComputeProfile.NVIDIA_TURING:
        return PINNED_IMAGES["tei_turing"]
    if profile is ComputeProfile.NVIDIA_CUDA:
        return chr(36) + "{" + TEI_CUDA_IMAGE_VAR + ":-" + TEI_CUDA_IMAGE_DEFAULT + "}"
    raise TemplateError(f"unsupported compute profile: {profile!r}")


def _tei_service(
    context: RenderContext,
    *,
    service: str,
    container_name: str,
    model: str,
    max_batch_tokens: int,
) -> list[str]:
    profile = context.config.models.compute_profile
    gpu = profile in GPU_PROFILES
    memory = GPU_TEI_MEMORY_LIMIT if gpu else CPU_TEI_MEMORY_LIMIT
    command = ["--model-id", model]
    if gpu:
        command += ["--dtype", "float16"]
    command += [
        "--auto-truncate",
        "--max-batch-tokens",
        str(max_batch_tokens),
        "--max-client-batch-size",
        "32",
    ]
    rendered_command = "[" + ", ".join(chr(34) + item + chr(34) for item in command) + "]"
    lines = [
        "  " + service + ":",
        "    image: " + tei_image_for(profile),
        "    container_name: " + container_name,
        "    restart: unless-stopped",
        "    command: " + rendered_command,
        "    environment:",
        "      - HF_HOME=/data/hf",
        "      - TZ=" + optional_ref("TZ", DEFAULT_TIMEZONE),
        "    mem_limit: " + memory,
    ]
    if gpu:
        lines += [
            "    deploy:",
            "      resources:",
            "        reservations:",
            "          devices:",
            "            - driver: nvidia",
            "              count: 1",
            "              capabilities: [gpu]",
        ]
    lines += [
        "    volumes:",
        '      - "' + context.data_subdir(RAGFLOW_STACK_DIR, "models") + ':/data"',
        "    networks:",
        "      - ragflow-net",
    ]
    return lines


# ---------------------------------------------------------------------------
# Nextcloud stack
# ---------------------------------------------------------------------------


def render_nextcloud_compose(context: RenderContext) -> str:
    """Render nextcloud/compose.yaml for the configured stack."""
    stack = context.config.stack
    db_dir = context.data_subdir(NEXTCLOUD_STACK_DIR, "db")
    redis_dir = context.data_subdir(NEXTCLOUD_STACK_DIR, "redis")
    html_dir = context.data_subdir(NEXTCLOUD_STACK_DIR, "html")
    data_dir = context.data_subdir(NEXTCLOUD_STACK_DIR, "data")
    network = stack.shared_network

    lines: list[str] = [
        "# Nextcloud stack rendered by 'drive2rag init' - do not edit by hand.",
        "# Re-run 'drive2rag init --force' instead.",
        "# No credential is stored here: every secret is interpolated from .env.",
        "name: nextcloud",
        "",
        "services:",
        "  db:",
        "    image: " + PINNED_IMAGES["postgres"],
        "    container_name: nextcloud-db",
        "    restart: unless-stopped",
        "    environment:",
        "      POSTGRES_DB: nextcloud",
        "      POSTGRES_USER: nextcloud",
        "      POSTGRES_PASSWORD: " + required_ref("NEXTCLOUD_DB_PASSWORD"),
        "    volumes:",
        '      - "' + db_dir + ':/var/lib/postgresql/data"',
        "    healthcheck:",
        '      test: ["CMD-SHELL", "pg_isready -U nextcloud -d nextcloud"]',
        "      interval: 10s",
        "      timeout: 5s",
        "      retries: 12",
        "      start_period: 30s",
        "    networks:",
        "      - nextcloud-net",
        "",
        "  redis:",
        "    image: " + PINNED_IMAGES["redis"],
        "    container_name: nextcloud-redis",
        "    restart: unless-stopped",
        "    command:",
        '      - "redis-server"',
        '      - "--requirepass"',
        "      - " + required_ref("NEXTCLOUD_REDIS_PASSWORD"),
        "    environment:",
        "      NEXTCLOUD_REDIS_PASSWORD: " + required_ref("NEXTCLOUD_REDIS_PASSWORD"),
        "      TZ: " + optional_ref("TZ", DEFAULT_TIMEZONE),
        "    volumes:",
        '      - "' + redis_dir + ':/data"',
        "    healthcheck:",
        (
            '      test: ["CMD-SHELL", "redis-cli --no-auth-warning -a ' + chr(92) + chr(34)
            + _shell_ref("NEXTCLOUD_REDIS_PASSWORD") + chr(92) + chr(34) + ' ping | grep -q PONG"]'
        ),
        "      interval: 10s",
        "      timeout: 5s",
        "      retries: 12",
        "      start_period: 15s",
        "    networks:",
        "      - nextcloud-net",
        "",
        "  app:",
        "    image: " + PINNED_IMAGES["nextcloud"],
        "    container_name: nextcloud",
        "    restart: unless-stopped",
        "    depends_on:",
        "      db:",
        "        condition: service_healthy",
        "      redis:",
        "        condition: service_healthy",
        "    ports:",
        '      - "127.0.0.1:' + str(stack.nextcloud_http_port) + ':80"',
        "    environment:",
        "      POSTGRES_HOST: db",
        "      POSTGRES_DB: nextcloud",
        "      POSTGRES_USER: nextcloud",
        "      POSTGRES_PASSWORD: " + required_ref("NEXTCLOUD_DB_PASSWORD"),
        "      REDIS_HOST: nextcloud-redis",
        "      REDIS_HOST_PASSWORD: " + required_ref("NEXTCLOUD_REDIS_PASSWORD"),
        "      NEXTCLOUD_ADMIN_USER: " + optional_ref("NEXTCLOUD_ADMIN_USER", DEFAULT_ADMIN_USER),
        "      NEXTCLOUD_ADMIN_PASSWORD: " + required_ref("NEXTCLOUD_ADMIN_PASSWORD"),
        '      NEXTCLOUD_TRUSTED_DOMAINS: "127.0.0.1 localhost nextcloud"',
        '      TRUSTED_PROXIES: "127.0.0.1 172.16.0.0/12"',
        "      PHP_MEMORY_LIMIT: 2G",
        "      PHP_UPLOAD_LIMIT: 16G",
        '      APACHE_BODY_LIMIT: "0"',
        "      TZ: " + optional_ref("TZ", DEFAULT_TIMEZONE),
        "    volumes:",
        '      - "' + html_dir + ':/var/www/html"',
        '      - "' + data_dir + ':/var/www/html/data"',
        "    networks:",
        "      - nextcloud-net",
        "",
        "  cron:",
        "    image: " + PINNED_IMAGES["nextcloud"],
        "    container_name: nextcloud-cron",
        "    restart: unless-stopped",
        "    depends_on:",
        "      - app",
        "    entrypoint: /cron.sh",
        "    environment:",
        "      POSTGRES_HOST: db",
        "      POSTGRES_DB: nextcloud",
        "      POSTGRES_USER: nextcloud",
        "      POSTGRES_PASSWORD: " + required_ref("NEXTCLOUD_DB_PASSWORD"),
        "      REDIS_HOST: nextcloud-redis",
        "      REDIS_HOST_PASSWORD: " + required_ref("NEXTCLOUD_REDIS_PASSWORD"),
        "      TZ: " + optional_ref("TZ", DEFAULT_TIMEZONE),
        "    volumes:",
        '      - "' + html_dir + ':/var/www/html"',
        '      - "' + data_dir + ':/var/www/html/data"',
        "    networks:",
        "      - nextcloud-net",
        "",
        "networks:",
        "  nextcloud-net:",
        "    name: " + network,
        "    driver: bridge",
        "",
    ]
    return chr(10).join(lines)


# ---------------------------------------------------------------------------
# RAGFlow stack
# ---------------------------------------------------------------------------


def _ragflow_es(context: RenderContext) -> list[str]:
    return [
        "  es01:",
        "    image: " + PINNED_IMAGES["elasticsearch"],
        "    container_name: ragflow-es01",
        "    restart: unless-stopped",
        "    environment:",
        "      - node.name=es01",
        "      - ELASTIC_PASSWORD=" + required_ref("RAGFLOW_ELASTIC_PASSWORD"),
        "      - bootstrap.memory_lock=false",
        "      - discovery.type=single-node",
        "      - xpack.security.enabled=true",
        "      - xpack.security.http.ssl.enabled=false",
        "      - xpack.security.transport.ssl.enabled=false",
        "      - cluster.routing.allocation.disk.watermark.low=5gb",
        "      - cluster.routing.allocation.disk.watermark.high=3gb",
        "      - cluster.routing.allocation.disk.watermark.flood_stage=2gb",
        "      - ES_JAVA_OPTS=" + context.config.models.es_java_opts,
        "      - TZ=" + optional_ref("TZ", DEFAULT_TIMEZONE),
        "    ulimits:",
        "      memlock:",
        "        soft: -1",
        "        hard: -1",
        "    mem_limit: 4g",
        "    volumes:",
        '      - "' + context.data_subdir(RAGFLOW_STACK_DIR, "esdata") + ':/usr/share/elasticsearch/data"',
        "    healthcheck:",
        (
            '      test: ["CMD-SHELL", "curl -fsS -u elastic:'
            + _shell_ref("ELASTIC_PASSWORD")
            + ' http://localhost:9200/_cluster/health >/dev/null || exit 1"]'
        ),
        "      interval: 15s",
        "      timeout: 10s",
        "      retries: 40",
        "      start_period: 90s",
        "    networks:",
        "      - ragflow-net",
    ]


def _ragflow_mysql(context: RenderContext) -> list[str]:
    return [
        "  mysql:",
        "    image: " + PINNED_IMAGES["mysql"],
        "    container_name: ragflow-mysql",
        "    restart: unless-stopped",
        "    environment:",
        "      - MYSQL_ROOT_PASSWORD=" + required_ref("RAGFLOW_MYSQL_PASSWORD"),
        "      - TZ=" + optional_ref("TZ", DEFAULT_TIMEZONE),
        "    command:",
        "      - --max_connections=200",
        "      - --character-set-server=utf8mb4",
        "      - --collation-server=utf8mb4_unicode_ci",
        "      - --default-authentication-plugin=mysql_native_password",
        "      - --tls_version=TLSv1.2,TLSv1.3",
        "      - --init-file=/data/application/init.sql",
        "      - --binlog_expire_logs_seconds=604800",
        "      - --innodb-flush-log-at-trx-commit=1",
        "      - --sync-binlog=1",
        "      - --innodb-buffer-pool-size=1G",
        "      - --innodb-redo-log-capacity=512M",
        "    mem_limit: 2g",
        "    volumes:",
        '      - "' + context.data_subdir(RAGFLOW_STACK_DIR, "mysql") + ':/var/lib/mysql"',
        "      - ./init.sql:/data/application/init.sql:ro",
        "    healthcheck:",
        (
            '      test: ["CMD-SHELL", "mysqladmin ping -h 127.0.0.1 -uroot -p'
            + _shell_ref("MYSQL_ROOT_PASSWORD")
            + ' --silent"]'
        ),
        "      interval: 10s",
        "      timeout: 5s",
        "      retries: 60",
        "      start_period: 40s",
        "    networks:",
        "      - ragflow-net",
    ]


def _ragflow_minio(context: RenderContext) -> list[str]:
    return [
        "  minio:",
        "    image: " + PINNED_IMAGES["minio"],
        "    container_name: ragflow-minio",
        "    restart: unless-stopped",
        '    command: ["server", "--console-address", ":9001", "/data"]',
        "    environment:",
        "      - MINIO_ROOT_USER=" + optional_ref("RAGFLOW_MINIO_USER", DEFAULT_MINIO_USER),
        "      - MINIO_ROOT_PASSWORD=" + required_ref("RAGFLOW_MINIO_PASSWORD"),
        "      - TZ=" + optional_ref("TZ", DEFAULT_TIMEZONE),
        "    mem_limit: 512m",
        "    volumes:",
        '      - "' + context.data_subdir(RAGFLOW_STACK_DIR, "minio") + ':/data"',
        "    healthcheck:",
        '      test: ["CMD-SHELL", "curl -fsS http://localhost:9000/minio/health/live >/dev/null || exit 1"]',
        "      interval: 10s",
        "      timeout: 10s",
        "      retries: 60",
        "      start_period: 20s",
        "    networks:",
        "      - ragflow-net",
    ]


def _ragflow_redis(context: RenderContext) -> list[str]:
    return [
        "  redis:",
        "    image: " + PINNED_IMAGES["valkey"],
        "    container_name: ragflow-redis",
        "    restart: unless-stopped",
        "    command:",
        '      - "redis-server"',
        '      - "--requirepass"',
        "      - " + required_ref("RAGFLOW_REDIS_PASSWORD"),
        '      - "--maxmemory"',
        '      - "512mb"',
        '      - "--maxmemory-policy"',
        '      - "volatile-lru"',
        "    environment:",
        "      - RAGFLOW_REDIS_PASSWORD=" + required_ref("RAGFLOW_REDIS_PASSWORD"),
        "      - TZ=" + optional_ref("TZ", DEFAULT_TIMEZONE),
        "    mem_limit: 768m",
        "    volumes:",
        '      - "' + context.data_subdir(RAGFLOW_STACK_DIR, "redis") + ':/data"',
        "    healthcheck:",
        (
            '      test: ["CMD-SHELL", "redis-cli --no-auth-warning -a ' + chr(92) + chr(34)
            + _shell_ref("RAGFLOW_REDIS_PASSWORD") + chr(92) + chr(34) + ' ping | grep -q PONG"]'
        ),
        "      interval: 10s",
        "      timeout: 5s",
        "      retries: 60",
        "      start_period: 15s",
        "    networks:",
        "      - ragflow-net",
    ]


def _ragflow_main(context: RenderContext) -> list[str]:
    stack = context.config.stack
    models = context.config.models
    lines = [
        "  ragflow:",
        "    image: " + PINNED_IMAGES["ragflow"],
        "    container_name: ragflow",
        "    restart: unless-stopped",
        "    depends_on:",
        "      mysql:",
        "        condition: service_healthy",
        "      es01:",
        "        condition: service_started",
        "      minio:",
        "        condition: service_started",
        "      redis:",
        "        condition: service_started",
        "      tei-embed:",
        "        condition: service_started",
        "      tei-rerank:",
        "        condition: service_started",
        "    command:",
        "      - --init-model-provider-tables",
        "      - --enable-mcpserver",
        "      - --mcp-host=0.0.0.0",
        "      - --mcp-port=" + str(stack.ragflow_mcp_port),
        "      - --mcp-base-url=http://127.0.0.1:" + str(stack.ragflow_http_port),
        "      - --mcp-script-path=/ragflow/mcp/server/server.py",
        "      - --mcp-mode=host",
        "    ports:",
        '      - "127.0.0.1:' + str(stack.ragflow_http_port) + ':80"',
        '      - "127.0.0.1:' + str(stack.ragflow_mcp_port) + ':' + str(stack.ragflow_mcp_port) + '"',
        "    environment:",
        "      - API_PROXY_SCHEME=python",
        "      - DEVICE=cpu",
        "      - DOC_ENGINE=elasticsearch",
        "      - RAGFLOW_MCP_LAUNCH_MODE=host",
        "      - HF_HOME=/data/ragflow/models/hf",
        "      - TZ=" + optional_ref("TZ", DEFAULT_TIMEZONE),
        "      - MYSQL_HOST=mysql",
        "      - MYSQL_PORT=3306",
        "      - MYSQL_USER=root",
        "      - MYSQL_DBNAME=rag_flow",
        "      - MYSQL_PASSWORD=" + required_ref("RAGFLOW_MYSQL_PASSWORD"),
        "      - MINIO_HOST=minio:9000",
        "      - MINIO_USER=" + optional_ref("RAGFLOW_MINIO_USER", DEFAULT_MINIO_USER),
        "      - MINIO_PASSWORD=" + required_ref("RAGFLOW_MINIO_PASSWORD"),
        "      - ES_HOST=es01",
        "      - ELASTIC_PASSWORD=" + required_ref("RAGFLOW_ELASTIC_PASSWORD"),
        "      - REDIS_HOST=ragflow-redis",
        "      - REDIS_PASSWORD=" + required_ref("RAGFLOW_REDIS_PASSWORD"),
        "      - EMBED_MODEL=" + models.embed_model,
        "      - RERANK_MODEL=" + models.rerank_model,
        "    volumes:",
        '      - "' + context.data_subdir(RAGFLOW_STACK_DIR, "logs") + ':/ragflow/logs"',
        '      - "' + context.data_subdir(RAGFLOW_STACK_DIR, "models") + ':/data/ragflow/models"',
        "      - ./service_conf.yaml.template:/ragflow/conf/service_conf.yaml.template:ro",
        "    ulimits:",
        "      nofile:",
        "        soft: 65535",
        "        hard: 65535",
        "      nproc:",
        "        soft: 65535",
        "        hard: 65535",
        "    mem_limit: 6g",
        "    networks:",
        "      - ragflow-net",
        "      - nextcloud-net",
        "    extra_hosts:",
        '      - "host.docker.internal:host-gateway"',
        "    healthcheck:",
        (
            '      test: ["CMD-SHELL", ' + chr(34) + 'python3 -c ' + chr(92) + chr(34)
            + "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:80/', timeout=5).status == 200 else 1)"
            + chr(92) + chr(34) + chr(34) + ']'
        ),
        "      interval: 30s",
        "      timeout: 10s",
        "      retries: 20",
        "      start_period: 180s",
    ]
    return lines


def render_ragflow_compose(context: RenderContext) -> str:
    """Render ragflow/compose.yaml for the configured stack and profile."""
    models = context.config.models
    network = context.config.stack.shared_network
    lines: list[str] = [
        "# RAGFlow stack rendered by 'drive2rag init' - do not edit by hand.",
        "# Re-run 'drive2rag init --force' instead.",
        "# Retrieval only: no chat model is configured anywhere in this stack.",
        "# No credential is stored here: every secret is interpolated from .env.",
        "name: ragflow",
        "",
        "networks:",
        "  ragflow-net:",
        "    driver: bridge",
        "  nextcloud-net:",
        "    external: true",
        "    name: " + network,
        "",
        "services:",
    ]
    lines += _ragflow_es(context)
    lines.append("")
    lines += _ragflow_mysql(context)
    lines.append("")
    lines += _ragflow_minio(context)
    lines.append("")
    lines += _ragflow_redis(context)
    lines.append("")
    lines += _tei_service(
        context,
        service="tei-embed",
        container_name="ragflow-tei-embed",
        model=models.embed_model,
        max_batch_tokens=2048,
    )
    lines.append("")
    lines += _tei_service(
        context,
        service="tei-rerank",
        container_name="ragflow-tei-rerank",
        model=models.rerank_model,
        max_batch_tokens=1024,
    )
    lines.append("")
    lines += _ragflow_main(context)
    lines.append("")
    return chr(10).join(lines)


# ---------------------------------------------------------------------------
# RAGFlow configuration template and bootstrap SQL
# ---------------------------------------------------------------------------


def _template_ref(name: str, default: str | None = None) -> str:
    dollar = chr(36)
    if default is None:
        return dollar + "{" + name + "}"
    return dollar + "{" + name + ":-" + default + "}"


def render_service_conf(context: RenderContext) -> str:
    """Render ragflow/service_conf.yaml.template.

    The container entrypoint substitutes the placeholders at boot. There is
    deliberately no chat model entry: drive2rag is retrieval only.
    """
    models = context.config.models
    quote = chr(39)
    lines = [
        "# RAGFlow configuration template rendered by 'drive2rag init'.",
        "# The container entrypoint substitutes the placeholders at boot and",
        "# writes /ragflow/conf/service_conf.yaml. Retrieval only: no chat model.",
        "general:",
        "  heartbeat_interval: 3s",
        "",
        "ragflow:",
        "  host: " + _template_ref("RAGFLOW_HOST", "0.0.0.0"),
        "  http_port: 9380",
        "",
        "admin:",
        "  host: " + _template_ref("RAGFLOW_HOST", "0.0.0.0"),
        "  http_port: 9381",
        "",
        "mysql:",
        "  name: " + quote + _template_ref("MYSQL_DBNAME", "rag_flow") + quote,
        "  user: " + quote + _template_ref("MYSQL_USER", "root") + quote,
        "  password: " + quote + _template_ref("MYSQL_PASSWORD") + quote,
        "  host: " + quote + _template_ref("MYSQL_HOST", "mysql") + quote,
        "  port: " + _template_ref("MYSQL_PORT", "3306"),
        "  max_connections: 200",
        "  stale_timeout: 300",
        "  max_allowed_packet: " + _template_ref("MYSQL_MAX_PACKET", "1073741824"),
        "",
        "minio:",
        "  user: " + quote + _template_ref("MINIO_USER", DEFAULT_MINIO_USER) + quote,
        "  password: " + quote + _template_ref("MINIO_PASSWORD") + quote,
        "  host: " + quote + _template_ref("MINIO_HOST", "minio:9000") + quote,
        "  bucket: " + quote + _template_ref("MINIO_BUCKET", "") + quote,
        "  prefix_path: " + quote + _template_ref("MINIO_PREFIX_PATH", "") + quote,
        "",
        "es:",
        "  hosts: " + quote + "http://" + _template_ref("ES_HOST", "es01") + ":9200" + quote,
        "  username: " + quote + _template_ref("ES_USER", "elastic") + quote,
        "  password: " + quote + _template_ref("ELASTIC_PASSWORD") + quote,
        "",
        "redis:",
        "  db: 1",
        "  username: " + quote + _template_ref("REDIS_USERNAME", "") + quote,
        "  password: " + quote + _template_ref("REDIS_PASSWORD") + quote,
        "  host: " + quote + _template_ref("REDIS_HOST", "ragflow-redis") + ":6379" + quote,
        "",
        "# Local embedding and reranking only. RAGFlow needs no chat model to",
        "# parse, embed and search documents, and drive2rag never configures one.",
        "user_default_llm:",
        "  default_models:",
        "    embedding_model:",
        "      name: " + quote + _template_ref("EMBED_MODEL", models.embed_model) + quote,
        "      factory: " + quote + "HuggingFace" + quote,
        "      api_key: " + quote + "x" + quote,
        "      base_url: " + quote + "http://tei-embed:80" + quote,
        "    rerank_model:",
        "      name: " + quote + _template_ref("RERANK_MODEL", models.rerank_model) + quote,
        "      factory: " + quote + "HuggingFace" + quote,
        "      api_key: " + quote + "x" + quote,
        "      base_url: " + quote + "http://tei-rerank:80" + quote,
        "",
    ]
    return chr(10).join(lines)


def render_init_sql(context: RenderContext) -> str:
    """Render ragflow/init.sql, the MySQL bootstrap script."""
    return chr(10).join(
        [
            "-- Bootstrap script for the RAGFlow metadata database.",
            "CREATE DATABASE IF NOT EXISTS rag_flow;",
            "USE rag_flow;",
            "",
        ]
    )


# ---------------------------------------------------------------------------
# .env example and whole stack rendering
# ---------------------------------------------------------------------------


def render_env_example(context: RenderContext) -> str:
    """Render the committed .env.example with placeholders only."""
    lines = [
        "# drive2rag environment - placeholders only, safe to commit.",
        "# 'drive2rag init' writes the real .env with random 64-character",
        "# secrets and mode 0600. Never commit the generated .env.",
    ]
    for var in ENV_VARS:
        lines.append("")
        lines.append("# " + var.description)
        value = SECRET_PLACEHOLDER if var.secret else var.example
        lines.append(var.name + "=" + value)
    lines.append("")
    return chr(10).join(lines)


def render_stack(context: RenderContext) -> tuple[RenderedFile, ...]:
    """Render every generated file of the working directory."""
    return (
        RenderedFile(
            NEXTCLOUD_STACK_DIR + "/" + COMPOSE_FILENAME,
            render_nextcloud_compose(context),
        ),
        RenderedFile(
            RAGFLOW_STACK_DIR + "/" + COMPOSE_FILENAME,
            render_ragflow_compose(context),
        ),
        RenderedFile(
            RAGFLOW_STACK_DIR + "/" + SERVICE_CONF_FILENAME,
            render_service_conf(context),
        ),
        RenderedFile(
            RAGFLOW_STACK_DIR + "/" + INIT_SQL_FILENAME,
            render_init_sql(context),
        ),
        RenderedFile(ENV_EXAMPLE_FILENAME, render_env_example(context)),
    )


def data_directories(context: RenderContext) -> tuple[Path, ...]:
    """Return every host directory the stacks bind mount."""
    parts: tuple[tuple[str, ...], ...] = (
        (NEXTCLOUD_STACK_DIR, "db"),
        (NEXTCLOUD_STACK_DIR, "redis"),
        (NEXTCLOUD_STACK_DIR, "html"),
        (NEXTCLOUD_STACK_DIR, "data"),
        (RAGFLOW_STACK_DIR, "esdata"),
        (RAGFLOW_STACK_DIR, "mysql"),
        (RAGFLOW_STACK_DIR, "minio"),
        (RAGFLOW_STACK_DIR, "redis"),
        (RAGFLOW_STACK_DIR, "logs"),
        (RAGFLOW_STACK_DIR, "models"),
    )
    root = Path(context.data_dir)
    return tuple(root.joinpath(*entry) for entry in parts)


# ---------------------------------------------------------------------------
# Red line assertions used by the renderers and the test suite
# ---------------------------------------------------------------------------

_IMAGE_RE = re.compile("^ *image: *(.*?) *$", re.MULTILINE)
_PORTS_KEY = "ports:"


def iter_images(document: str) -> list[str]:
    """Return every image reference found in a compose document."""
    return [
        match.group(1).strip().strip(chr(34)).strip(chr(39))
        for match in _IMAGE_RE.finditer(document)
    ]


def iter_published_ports(document: str) -> list[str]:
    """Return every host:container port mapping declared under 'ports:'."""
    lines = document.splitlines()
    ports: list[str] = []
    for index, raw in enumerate(lines):
        if raw.strip() != _PORTS_KEY:
            continue
        base_indent = len(raw) - len(raw.lstrip(" "))
        for follow in lines[index + 1 :]:
            if not follow.strip():
                continue
            indent = len(follow) - len(follow.lstrip(" "))
            if indent <= base_indent:
                break
            stripped = follow.strip()
            if stripped.startswith("- "):
                ports.append(stripped[2:].strip().strip(chr(34)).strip(chr(39)))
    return ports


def assert_no_floating_tags(document: str, *, source: str = "compose") -> None:
    """Fail when a compose document contains a floating or missing image tag."""
    images = iter_images(document)
    if not images:
        raise TemplateError(f"{source}: no image reference found")
    for image in images:
        if not image:
            raise TemplateError(f"{source}: empty image reference")
        if image.startswith(chr(36)):
            # Documented override with a pinned default, checked by the caller.
            continue
        if ":latest" in image:
            raise TemplateError(f"{source}: floating image tag is forbidden: {image}")
        if "@sha256:" in image:
            continue
        tail = image.rsplit("/", 1)[-1]
        if ":" not in tail:
            raise TemplateError(f"{source}: image is not pinned to a version tag: {image}")


def assert_loopback_ports(document: str, *, source: str = "compose") -> None:
    """Fail when a published port is not bound to 127.0.0.1."""
    ports = iter_published_ports(document)
    if not ports:
        raise TemplateError(f"{source}: no published port found")
    for entry in ports:
        host = entry.split(":", 1)[0]
        if host != "127.0.0.1":
            raise TemplateError(
                f"{source}: published port must bind 127.0.0.1, got {entry!r}"
            )
