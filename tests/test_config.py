"""Contract tests for the frozen drive2rag configuration and CLI surface."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from drive2rag import __version__
from drive2rag.cli import app
from drive2rag.config import (
    ENV_FILE_MODE,
    ComputeProfile,
    ConfigError,
    Drive2RagConfig,
    ModelConfig,
    StackConfig,
    SyncConfig,
    default_config,
    load_config,
    parse_env_file,
    parse_env_text,
    redact_env_values,
    save_config,
    write_env_file,
)

runner = CliRunner()

CLI_COMMAND_NAMES = (
    "init",
    "up",
    "down",
    "status",
    "prep-docker",
    "user",
    "mcp-config",
    "doctor",
)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


def test_default_config_matches_the_frozen_contract() -> None:
    cfg = default_config()

    assert cfg.version == 1
    assert cfg.stack.data_dir
    assert cfg.stack.shared_network == "nextcloud_nextcloud-net"
    assert cfg.stack.nextcloud_http_port == 8880
    assert cfg.stack.ragflow_http_port == 9380
    assert cfg.stack.ragflow_mcp_port == 9382

    assert cfg.models.compute_profile is ComputeProfile.CPU
    assert cfg.models.embed_model == "BAAI/bge-m3"
    assert cfg.models.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert cfg.models.embedding_batch_size == 2
    assert cfg.models.es_java_opts == "-Xms2g -Xmx3g"

    assert cfg.endpoints.nextcloud_internal_url == (
        "http://nextcloud/remote.php/dav/files"
    )
    assert cfg.endpoints.ragflow_api_url == "http://127.0.0.1:9380"
    assert cfg.endpoints.ragflow_mcp_url == "http://127.0.0.1:9382/mcp"

    assert cfg.sync.excluded_paths == ("/Pictures/", "/AgentHistory/")


@pytest.mark.parametrize(
    ("profile", "expected_batch_size"),
    [
        (ComputeProfile.CPU, 2),
        (ComputeProfile.NVIDIA_TURING, 8),
        (ComputeProfile.NVIDIA_CUDA, 8),
        ("nvidia-cuda", 8),
    ],
)
def test_default_config_derives_batch_size(profile, expected_batch_size) -> None:
    cfg = default_config(profile)

    assert cfg.models.compute_profile is ComputeProfile(profile)
    assert cfg.models.embedding_batch_size == expected_batch_size


def test_example_config_matches_the_frozen_contract() -> None:
    example = Path(__file__).resolve().parents[1] / "drive2rag.example.yaml"

    assert example.is_file()
    assert load_config(example) == Drive2RagConfig()


# ---------------------------------------------------------------------------
# YAML persistence
# ---------------------------------------------------------------------------


def test_yaml_round_trip(tmp_path) -> None:
    cfg = default_config("nvidia-cuda")
    target = tmp_path / "drive2rag.yaml"

    written = save_config(cfg, target)

    assert written == target
    assert target.is_file()
    document = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert document["models"]["compute_profile"] == "nvidia-cuda"
    assert document["sync"]["excluded_paths"] == ["/Pictures/", "/AgentHistory/"]
    assert load_config(target) == cfg


def test_load_config_fills_missing_sections_with_defaults(tmp_path) -> None:
    target = tmp_path / "drive2rag.yaml"
    target.write_text(
        "stack:\n  ragflow_http_port: 9999\nmodels:\n  embed_model: custom/model\n",
        encoding="utf-8",
    )

    cfg = load_config(target)

    assert cfg.stack.ragflow_http_port == 9999
    assert cfg.stack.nextcloud_http_port == 8880
    assert cfg.models.embed_model == "custom/model"
    assert cfg.models.rerank_model == "BAAI/bge-reranker-v2-m3"


def test_load_config_on_empty_document_returns_defaults(tmp_path) -> None:
    target = tmp_path / "drive2rag.yaml"
    target.write_text("", encoding="utf-8")

    assert load_config(target) == Drive2RagConfig()


def test_load_config_missing_file_raises(tmp_path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "absent.yaml")


def test_load_config_rejects_unknown_keys(tmp_path) -> None:
    target = tmp_path / "drive2rag.yaml"
    target.write_text("models:\n  compute_profil: cpu\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="unknown key"):
        load_config(target)


def test_load_config_rejects_non_mapping_document(tmp_path) -> None:
    target = tmp_path / "drive2rag.yaml"
    target.write_text("- one\n- two\n", encoding="utf-8")

    with pytest.raises(ConfigError):
        load_config(target)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_profile", ["quantum", "nvidia", "gpu", "", "cuda"])
def test_invalid_compute_profile_raises(bad_profile) -> None:
    with pytest.raises(ConfigError, match="compute_profile"):
        ModelConfig(compute_profile=bad_profile)


def test_invalid_compute_profile_in_yaml_raises(tmp_path) -> None:
    target = tmp_path / "drive2rag.yaml"
    target.write_text("models:\n  compute_profile: quantum\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="compute_profile"):
        load_config(target)


def test_duplicate_ports_are_rejected() -> None:
    with pytest.raises(ConfigError, match="distinct"):
        StackConfig(nextcloud_http_port=9380)


def test_port_must_be_in_range() -> None:
    with pytest.raises(ConfigError, match="between"):
        StackConfig(nextcloud_http_port=70000)


def test_embedding_batch_size_must_be_2_or_8() -> None:
    with pytest.raises(ConfigError, match="embedding_batch_size"):
        ModelConfig(embedding_batch_size=3)


def test_es_java_opts_requires_both_heap_bounds() -> None:
    with pytest.raises(ConfigError, match="es_java_opts"):
        ModelConfig(es_java_opts="-Xmx3g")


def test_excluded_paths_must_be_absolute() -> None:
    with pytest.raises(ConfigError, match="excluded_paths"):
        SyncConfig(excluded_paths=("Pictures",))


def test_endpoints_must_be_http_urls() -> None:
    with pytest.raises(ConfigError, match="ragflow_api_url"):
        Drive2RagConfig.from_dict(
            {"endpoints": {"ragflow_api_url": "ftp://127.0.0.1:9380"}}
        )


# ---------------------------------------------------------------------------
# .env handling
# ---------------------------------------------------------------------------


def test_env_file_round_trip_and_permissions(tmp_path) -> None:
    values = {
        "NEXTCLOUD_ADMIN_PASSWORD": 'pa"ss word',
        "RAGFLOW_API_KEY": "s3cr3t-value",
        "MYSQL_PORT": "3306",
        "TZ": "Europe/London",
    }
    target = tmp_path / ".env"

    written = write_env_file(values, target)

    assert written == target
    assert parse_env_file(target) == values
    if os.name == "posix":
        assert stat.S_IMODE(target.stat().st_mode) == ENV_FILE_MODE


def test_parse_env_text_handles_comments_quotes_and_export() -> None:
    text = (
        "# a comment\n"
        "\n"
        "A=1\n"
        "export B='two words'\n"
        'C="three"\n'
    )

    assert parse_env_text(text) == {"A": "1", "B": "two words", "C": "three"}


def test_parse_env_text_rejects_malformed_lines() -> None:
    with pytest.raises(ConfigError, match="KEY=VALUE"):
        parse_env_text("GOOD=1\nnot-an-assignment\n")


def test_parse_env_text_rejects_duplicate_keys() -> None:
    with pytest.raises(ConfigError, match="duplicate"):
        parse_env_text("A=1\nA=2\n")


def test_write_env_file_rejects_multiline_values(tmp_path) -> None:
    with pytest.raises(ConfigError, match="single line"):
        write_env_file({"BAD": "line1\nline2"}, tmp_path / ".env")


def test_write_env_file_rejects_invalid_names(tmp_path) -> None:
    with pytest.raises(ConfigError, match="variable name"):
        write_env_file({"1BAD": "x"}, tmp_path / ".env")


def test_redact_env_values_masks_secrets() -> None:
    values = {
        "NEXTCLOUD_ADMIN_PASSWORD": "hunter2",
        "RAGFLOW_API_KEY": "s3cr3t-value",
        "TZ": "Europe/London",
    }

    redacted = redact_env_values(values)

    assert "hunter2" not in json.dumps(redacted)
    assert "s3cr3t-value" not in json.dumps(redacted)
    assert redacted["TZ"] == "Europe/London"


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------


def test_cli_version_runs() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_cli_help_runs_and_lists_every_command() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for name in CLI_COMMAND_NAMES:
        assert name in result.stdout


def test_cli_user_subcommands_are_registered() -> None:
    result = runner.invoke(app, ["user", "--help"])

    assert result.exit_code == 0
    assert "add" in result.stdout
    assert "remove" in result.stdout


@pytest.mark.parametrize(
    "argv",
    [
        ["init"],
        ["up"],
        ["down"],
        ["status"],
        ["prep-docker"],
        ["user", "add"],
        ["user", "remove"],
        ["mcp-config"],
        ["doctor"],
    ],
)
def test_every_command_is_implemented(argv) -> None:
    result = runner.invoke(app, [*argv, "--help"])

    assert result.exit_code == 0
    assert "not implemented" not in result.stdout


def test_no_placeholder_code_is_left_in_the_cli() -> None:
    cli_source = Path(__file__).resolve().parents[1] / "src" / "drive2rag" / "cli.py"
    text = cli_source.read_text(encoding="utf-8")

    assert "_not_implemented" not in text
    assert "EXIT_NOT_IMPLEMENTED" not in text
