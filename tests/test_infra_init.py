"""Tests for the 'drive2rag init' working directory rendering."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from drive2rag import __version__
from drive2rag.cli import app
from drive2rag.config import (
    ENV_FILE_MODE,
    ComputeProfile,
    Drive2RagConfig,
    default_config,
    load_config,
    parse_env_file,
)
from drive2rag.infra.init_cmd import InitError, apply_overrides, initialize
from drive2rag.infra.templates import (
    CPU_TEI_MEMORY_LIMIT,
    GPU_TEI_MEMORY_LIMIT,
    ENV_VARS,
    PINNED_IMAGES,
    SECRET_LENGTH,
    assert_loopback_ports,
    assert_no_floating_tags,
    generate_env_values,
    generate_secret,
    iter_images,
    render_ragflow_compose,
    render_nextcloud_compose,
    RenderContext,
)

runner = CliRunner()

GENERATED_FILES = (
    "nextcloud/compose.yaml",
    "ragflow/compose.yaml",
    "ragflow/service_conf.yaml.template",
    "ragflow/init.sql",
    ".env",
    ".env.example",
)


def _env_value(name: str) -> str:
    return "value-" + name


def make_workdir(tmp_path: Path, *, profile: str | None = None) -> Path:
    config_path = tmp_path / "drive2rag.yaml"
    initialize(config_path, profile=profile)
    return tmp_path


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Layout and secrets
# ---------------------------------------------------------------------------


def test_init_renders_every_generated_file(tmp_path) -> None:
    result = initialize(tmp_path / "drive2rag.yaml")

    for relative in GENERATED_FILES:
        target = tmp_path / relative
        assert target.is_file(), relative
        assert target.stat().st_size > 0, relative

    assert (tmp_path / "drive2rag.yaml").is_file()
    assert result.created_config is True
    assert result.config_path == tmp_path / "drive2rag.yaml"
    assert result.data_dir == (tmp_path / "drive2rag-data").resolve()


def test_init_creates_the_data_directories(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml")

    for relative in (
        "drive2rag-data/nextcloud/db",
        "drive2rag-data/nextcloud/redis",
        "drive2rag-data/nextcloud/html",
        "drive2rag-data/nextcloud/data",
        "drive2rag-data/ragflow/esdata",
        "drive2rag-data/ragflow/mysql",
        "drive2rag-data/ragflow/minio",
        "drive2rag-data/ragflow/redis",
        "drive2rag-data/ragflow/logs",
        "drive2rag-data/ragflow/models",
    ):
        assert (tmp_path / relative).is_dir(), relative


def test_init_generates_64_character_secrets(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml")
    values = parse_env_file(tmp_path / ".env")

    secrets = [var for var in ENV_VARS if var.secret]
    assert secrets
    for var in secrets:
        assert len(values[var.name]) == SECRET_LENGTH
        assert values[var.name].isalnum()

    passwords = {values[var.name] for var in secrets}
    assert len(passwords) == len(secrets), "every secret must be independently random"


def test_generated_secrets_differ_between_runs() -> None:
    first = generate_env_values()
    second = generate_env_values()

    assert first["NEXTCLOUD_ADMIN_PASSWORD"] != second["NEXTCLOUD_ADMIN_PASSWORD"]
    assert len(generate_secret()) == SECRET_LENGTH


def test_env_file_permissions_are_restrictive(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml")

    if os.name == "posix":
        mode = stat.S_IMODE((tmp_path / ".env").stat().st_mode)
        assert mode == ENV_FILE_MODE


def test_env_example_contains_placeholders_only(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml")
    example = read(tmp_path / ".env.example")
    values = parse_env_file(tmp_path / ".env")

    for var in ENV_VARS:
        assert var.name + "=" in example
    for var in ENV_VARS:
        if var.secret:
            assert values[var.name] not in example
    assert "REPLACE_WITH_64_RANDOM_CHARACTERS" in example


def test_existing_env_is_never_overwritten_without_force(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml")
    original = parse_env_file(tmp_path / ".env")

    with pytest.raises(InitError, match="force"):
        initialize(tmp_path / "drive2rag.yaml")
    assert parse_env_file(tmp_path / ".env") == original

    initialize(tmp_path / "drive2rag.yaml", force=True)
    rotated = parse_env_file(tmp_path / ".env")
    assert rotated["NEXTCLOUD_ADMIN_PASSWORD"] != original["NEXTCLOUD_ADMIN_PASSWORD"]


# ---------------------------------------------------------------------------
# Configuration overrides and contract compatibility
# ---------------------------------------------------------------------------


def test_config_file_round_trips_through_the_frozen_contract(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml")
    document = yaml.safe_load(read(tmp_path / "drive2rag.yaml"))

    assert document["version"] == 1
    assert load_config(tmp_path / "drive2rag.yaml") == Drive2RagConfig()


def test_profile_override_selects_the_tei_image(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml", profile="nvidia-turing")
    config = load_config(tmp_path / "drive2rag.yaml")
    ragflow = read(tmp_path / "ragflow/compose.yaml")

    assert config.models.compute_profile is ComputeProfile.NVIDIA_TURING
    assert config.models.embedding_batch_size == 8
    assert PINNED_IMAGES["tei_turing"] in ragflow
    assert PINNED_IMAGES["tei_cpu"] not in ragflow


def test_data_dir_override_is_anchored_absolute_posix(tmp_path) -> None:
    config = apply_overrides(default_config(), data_dir="/srv/drive2rag-data")
    context = RenderContext.create(config, tmp_path)
    nextcloud = render_nextcloud_compose(context)

    assert context.data_dir == "/srv/drive2rag-data"
    assert '"/srv/drive2rag-data/nextcloud/db:/var/lib/postgresql/data"' in nextcloud


def test_relative_data_dir_is_anchored_at_the_workdir(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml", data_dir="./data")
    config = load_config(tmp_path / "drive2rag.yaml")
    context = RenderContext.create(config, tmp_path)

    rendered = render_nextcloud_compose(context)
    assert context.data_dir == (tmp_path / "data").as_posix()
    assert context.data_dir in rendered


def test_bad_profile_override_is_rejected(tmp_path) -> None:
    with pytest.raises(InitError, match="compute profile"):
        initialize(tmp_path / "drive2rag.yaml", profile="quantum")


def test_apply_overrides_keeps_the_contract_types() -> None:
    config = default_config()
    overridden = apply_overrides(config, profile=ComputeProfile.NVIDIA_CUDA)

    assert isinstance(overridden, Drive2RagConfig)
    assert overridden.models.compute_profile is ComputeProfile.NVIDIA_CUDA
    assert overridden.models.embedding_batch_size == 8
    assert overridden.stack == config.stack


# ---------------------------------------------------------------------------
# CPU and GPU compose rendering
# ---------------------------------------------------------------------------


def test_cpu_profile_renders_the_cpu_tei_image(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml", profile="cpu")
    ragflow = read(tmp_path / "ragflow/compose.yaml")

    assert PINNED_IMAGES["tei_cpu"] in ragflow
    assert "mem_limit: " + CPU_TEI_MEMORY_LIMIT in ragflow
    assert "--dtype" not in ragflow
    assert "capabilities: [gpu]" not in ragflow


def test_gpu_profile_renders_float16_and_a_device_reservation(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml", profile="nvidia-turing")
    ragflow = read(tmp_path / "ragflow/compose.yaml")

    assert PINNED_IMAGES["tei_turing"] in ragflow
    assert "mem_limit: " + GPU_TEI_MEMORY_LIMIT in ragflow
    assert '"--dtype", "float16"' in ragflow
    assert "capabilities: [gpu]" in ragflow
    assert "driver: nvidia" in ragflow


def test_cuda_profile_uses_a_pinned_default_override(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml", profile="nvidia-cuda")
    ragflow = read(tmp_path / "ragflow/compose.yaml")

    assert "TEI_CUDA_IMAGE:-" + PINNED_IMAGES["tei_cuda"] in ragflow
    assert ":latest" not in ragflow


# ---------------------------------------------------------------------------
# Security red lines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile", ["cpu", "nvidia-turing", "nvidia-cuda"])
def test_rendered_stacks_have_no_floating_tags(tmp_path, profile) -> None:
    initialize(tmp_path / "drive2rag.yaml", profile=profile)

    for stack in ("nextcloud", "ragflow"):
        document = read(tmp_path / stack / "compose.yaml")
        assert ":latest" not in document
        assert_no_floating_tags(document, source=stack)


@pytest.mark.parametrize("profile", ["cpu", "nvidia-turing"])
def test_rendered_stacks_bind_loopback_only(tmp_path, profile) -> None:
    initialize(tmp_path / "drive2rag.yaml", profile=profile)

    nextcloud = read(tmp_path / "nextcloud/compose.yaml")
    ragflow = read(tmp_path / "ragflow/compose.yaml")
    for stack, document in (("nextcloud", nextcloud), ("ragflow", ragflow)):
        assert_loopback_ports(document, source=stack)
    assert "127.0.0.1:8880:80" in nextcloud
    assert "127.0.0.1:9380:80" in ragflow
    assert "127.0.0.1:9382:9382" in ragflow


def test_ragflow_red_lines_are_rendered(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml")
    ragflow = read(tmp_path / "ragflow/compose.yaml")

    assert "- DEVICE=cpu" in ragflow
    assert "- DOC_ENGINE=elasticsearch" in ragflow
    assert "- RAGFLOW_MCP_LAUNCH_MODE=host" in ragflow
    assert "- --mcp-mode=host" in ragflow
    assert "- REDIS_HOST=ragflow-redis" in ragflow
    assert "external: true" in ragflow
    assert "name: " + default_config().stack.shared_network in ragflow


def test_nextcloud_red_lines_are_rendered(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml")
    nextcloud = read(tmp_path / "nextcloud/compose.yaml")

    assert PINNED_IMAGES["nextcloud"] in nextcloud
    assert 'NEXTCLOUD_TRUSTED_DOMAINS: "127.0.0.1 localhost nextcloud"' in nextcloud
    assert "name: " + default_config().stack.shared_network in nextcloud


def test_no_chat_model_is_configured(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml")
    service_conf = read(tmp_path / "ragflow/service_conf.yaml.template")

    assert "chat_model" not in service_conf
    assert "user_default_llm" in service_conf
    assert "embedding_model" in service_conf
    assert "rerank_model" in service_conf
    assert "tei-embed:80" in service_conf
    assert "tei-rerank:80" in service_conf


def test_no_plaintext_secret_leaks_into_rendered_files(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml")
    values = parse_env_file(tmp_path / ".env")

    for relative in GENERATED_FILES:
        if relative == ".env":
            continue
        document = read(tmp_path / relative)
        for var in ENV_VARS:
            if var.secret:
                assert values[var.name] not in document


def test_images_are_all_pinned_to_known_versions(tmp_path) -> None:
    initialize(tmp_path / "drive2rag.yaml")
    known = set(PINNED_IMAGES.values())

    for stack in ("nextcloud", "ragflow"):
        for image in iter_images(read(tmp_path / stack / "compose.yaml")):
            if image.startswith(chr(36)):
                continue
            assert image in known, image


# ---------------------------------------------------------------------------
# CLI integration
# ---------------------------------------------------------------------------


def test_cli_init_renders_and_does_not_echo_secrets(tmp_path) -> None:
    config_path = tmp_path / "drive2rag.yaml"
    result = runner.invoke(app, ["init", "--config", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "environment" in result.output
    values = parse_env_file(tmp_path / ".env")
    assert values["NEXTCLOUD_ADMIN_PASSWORD"] not in result.output
    assert values["RAGFLOW_MYSQL_PASSWORD"] not in result.output


def test_cli_init_refuses_to_overwrite_env(tmp_path) -> None:
    config_path = tmp_path / "drive2rag.yaml"
    assert runner.invoke(app, ["init", "--config", str(config_path)]).exit_code == 0

    second = runner.invoke(app, ["init", "--config", str(config_path)])
    assert second.exit_code == 1
    assert "--force" in second.output

    forced = runner.invoke(app, ["init", "--config", str(config_path), "--force"])
    assert forced.exit_code == 0


def test_cli_init_accepts_profile_and_data_dir(tmp_path) -> None:
    config_path = tmp_path / "drive2rag.yaml"
    result = runner.invoke(
        app,
        [
            "init",
            "--config",
            str(config_path),
            "--profile",
            "nvidia-turing",
            "--data-dir",
            str(tmp_path / "big-data"),
        ],
    )

    assert result.exit_code == 0, result.output
    config = load_config(config_path)
    assert config.models.compute_profile is ComputeProfile.NVIDIA_TURING
    assert config.stack.data_dir == str(tmp_path / "big-data")
