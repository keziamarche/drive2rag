"""Infrastructure half of drive2rag: stack rendering and lifecycle.

Owner: Part 1 (`chen` / `@tubigbe`). The public surface is re-exported here so
that the CLI and the tests only ever import from one place.

Nothing in this package stores credentials: the generated `.env` is the only
place that holds secrets, it is written with mode `0600` and it is never
echoed back.
"""

from __future__ import annotations

from drive2rag.infra.templates import (
    COMPOSE_FILENAME,
    CPU_TEI_MEMORY_LIMIT,
    ENV_EXAMPLE_FILENAME,
    GPU_TEI_MEMORY_LIMIT,
    INIT_SQL_FILENAME,
    NEXTCLOUD_STACK_DIR,
    PINNED_IMAGES,
    RAGFLOW_STACK_DIR,
    SERVICE_CONF_FILENAME,
    RenderContext,
    RenderedFile,
    assert_loopback_ports,
    assert_no_floating_tags,
    data_directories,
    generate_env_values,
    generate_secret,
    render_env_example,
    render_init_sql,
    render_nextcloud_compose,
    render_ragflow_compose,
    render_service_conf,
    render_stack,
)

__all__ = [
    "COMPOSE_FILENAME",
    "CPU_TEI_MEMORY_LIMIT",
    "ENV_EXAMPLE_FILENAME",
    "GPU_TEI_MEMORY_LIMIT",
    "INIT_SQL_FILENAME",
    "NEXTCLOUD_STACK_DIR",
    "PINNED_IMAGES",
    "RAGFLOW_STACK_DIR",
    "SERVICE_CONF_FILENAME",
    "RenderContext",
    "RenderedFile",
    "assert_loopback_ports",
    "assert_no_floating_tags",
    "data_directories",
    "generate_env_values",
    "generate_secret",
    "render_env_example",
    "render_init_sql",
    "render_nextcloud_compose",
    "render_ragflow_compose",
    "render_service_conf",
    "render_stack",
]
