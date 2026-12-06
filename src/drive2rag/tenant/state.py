"""Tenant state and per-tenant secrets for drive2rag.

Two files are involved and they have very different sensitivity:

* .drive2rag/tenants.json - what exists for whom: Nextcloud uid, dataset ids,
  connector ids, quota, lifecycle stage. No secret ever goes in this file, so it
  is safe to copy into a ticket.
* .env (in the working directory) - the generated credentials. Per-tenant keys
  are appended here as RAGFLOW_<NAME>_API_KEY, NEXTCLOUD_<NAME>_APP_PASSWORD and
  NEXTCLOUD_<NAME>_LOGIN_PASSWORD. The file keeps mode 0600 and the CLI never
  prints its values.

The store is deliberately tiny: a JSON document plus a helper that merges
variables into the existing .env without dropping Part 1 secrets.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from drive2rag.config import (
    ENV_FILENAME,
    ENV_FILE_MODE,
    ConfigError,
    parse_env_file,
    write_env_file,
)

__all__ = [
    "STATE_DIRNAME",
    "STATE_FILENAME",
    "TENANT_STAGES",
    "TenantRecord",
    "TenantStateError",
    "TenantStore",
    "app_password_env",
    "api_key_env",
    "login_password_env",
    "tenant_env_suffix",
]

#: Directory holding non-secret CLI bookkeeping, relative to the working dir.
STATE_DIRNAME = ".drive2rag"
STATE_FILENAME = "tenants.json"
STATE_VERSION = 1

#: Lifecycle stages of one tenant record.
TENANT_STAGES = ("nextcloud", "datasets", "complete")

_ENV_SAFE_RE = re.compile(r"[^A-Za-z0-9_]")


class TenantStateError(RuntimeError):
    """Raised when the tenant state file cannot be read or written."""


def tenant_env_suffix(name: str) -> str:
    """Return the upper-case env suffix used for one tenant."""
    suffix = _ENV_SAFE_RE.sub("_", str(name).strip().upper())
    # Keep the environment variable name expressible in a shell.
    suffix = re.sub(r"_+", "_", suffix).strip("_")
    return suffix or "TENANT"


def api_key_env(name: str) -> str:
    """Environment variable that holds a tenant's RAGFlow API key."""
    return "RAGFLOW_" + tenant_env_suffix(name) + "_API_KEY"


def app_password_env(name: str) -> str:
    """Environment variable that holds a tenant's Nextcloud app password."""
    return "NEXTCLOUD_" + tenant_env_suffix(name) + "_APP_PASSWORD"


def login_password_env(name: str) -> str:
    """Environment variable that holds a tenant's Nextcloud login password."""
    return "NEXTCLOUD_" + tenant_env_suffix(name) + "_LOGIN_PASSWORD"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class TenantRecord:
    """One provisioned tenant. Contains identifiers only, never credentials."""

    name: str
    nextcloud_username: str
    display_name: str = ""
    quota: str = ""
    email: str = ""
    stage: str = "nextcloud"
    personal_dataset_name: str = ""
    personal_dataset_id: str = ""
    personal_connector_id: str = ""
    family_dataset_name: str = ""
    family_dataset_id: str = ""
    family_connector_id: str = ""
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        if self.stage not in TENANT_STAGES:
            raise TenantStateError(
                "unknown tenant stage " + repr(self.stage) + ", expected one of "
                + ", ".join(TENANT_STAGES)
            )
        if not self.name:
            raise TenantStateError("a tenant record needs a name")
        if not self.display_name:
            self.display_name = self.name

    # -- serialisation ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe form of this record."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Any) -> "TenantRecord":
        """Build a record from one JSON object."""
        if not isinstance(payload, dict):
            raise TenantStateError("tenant records must be JSON objects")
        known = {field_name for field_name in cls.__dataclass_fields__}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise TenantStateError("unknown tenant fields: " + ", ".join(unknown))
        return cls(**payload)

    # -- derived ------------------------------------------------------------

    @property
    def complete(self) -> bool:
        """Return True when provisioning finished."""
        return self.stage == "complete"

    def touch(self) -> None:
        """Refresh the updated_at marker."""
        self.updated_at = _utc_now()


class TenantStore:
    """Read and write the tenant state file and the generated .env secrets."""

    def __init__(self, workdir: str | os.PathLike[str]) -> None:
        self.workdir = Path(workdir)

    # -- locations ----------------------------------------------------------

    @property
    def state_dir(self) -> Path:
        return self.workdir / STATE_DIRNAME

    @property
    def state_path(self) -> Path:
        return self.state_dir / STATE_FILENAME

    @property
    def env_path(self) -> Path:
        return self.workdir / ENV_FILENAME

    # -- records ------------------------------------------------------------

    def load(self) -> list[TenantRecord]:
        """Return every tenant record, oldest first."""
        if not self.state_path.is_file():
            return []
        try:
            document = json.loads(self.state_path.read_text(encoding="utf-8"))
        except OSError as error:
            raise TenantStateError(
                "cannot read tenant state " + str(self.state_path) + ": " + str(error)
            ) from None
        except json.JSONDecodeError as error:
            raise TenantStateError(
                "tenant state " + str(self.state_path) + " is not valid JSON: " + str(error)
            ) from None
        if not isinstance(document, dict):
            raise TenantStateError("tenant state must be a JSON object")
        version = document.get("version")
        if version != STATE_VERSION:
            raise TenantStateError(
                "unsupported tenant state version "
                + repr(version)
                + ", expected "
                + str(STATE_VERSION)
            )
        tenants = document.get("tenants", [])
        if not isinstance(tenants, list):
            raise TenantStateError("tenant state 'tenants' must be a list")
        return [TenantRecord.from_dict(item) for item in tenants]

    def get(self, name: str) -> TenantRecord | None:
        """Return the record named name, or None."""
        wanted = str(name).strip().lower()
        for record in self.load():
            if record.name == wanted:
                return record
        return None

    def require(self, name: str) -> TenantRecord:
        """Return the record named name or raise a readable error."""
        record = self.get(name)
        if record is None:
            raise TenantStateError(
                "unknown tenant " + repr(name) + ": run 'drive2rag user add " + str(name).strip().lower() + "' first"
            )
        return record

    def upsert(self, record: TenantRecord) -> Path:
        """Insert or replace one record and return the state path."""
        if not isinstance(record, TenantRecord):
            raise TenantStateError("upsert() expects a TenantRecord")
        records = self.load()
        replaced = False
        for index, existing in enumerate(records):
            if existing.name == record.name:
                record.touch()
                records[index] = record
                replaced = True
                break
        if not replaced:
            records.append(record)
        self._write({"version": STATE_VERSION, "tenants": [item.to_dict() for item in records]})
        return self.state_path

    def drop(self, name: str) -> bool:
        """Remove one record; return True when it existed."""
        wanted = str(name).strip().lower()
        records = self.load()
        kept = [record for record in records if record.name != wanted]
        if len(kept) == len(records):
            return False
        self._write({"version": STATE_VERSION, "tenants": [item.to_dict() for item in kept]})
        return True

    def _write(self, document: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        body = json.dumps(document, indent=2, sort_keys=False) + "\n"
        _atomic_write(self.state_path, body, mode=0o600)

    # -- secrets ------------------------------------------------------------

    def read_env(self) -> dict[str, str]:
        """Return the current .env values (empty mapping when absent)."""
        if not self.env_path.is_file():
            return {}
        try:
            return parse_env_file(self.env_path)
        except ConfigError as error:
            raise TenantStateError(str(error)) from None

    def secret(self, key: str) -> str | None:
        """Return one .env value without logging it."""
        return self.read_env().get(key)

    def set_secrets(self, values: dict[str, str]) -> Path:
        """Merge variables into the generated .env and return its path."""
        clean = {key: value for key, value in values.items() if value is not None}
        if not clean:
            return self.env_path
        merged = self.read_env()
        merged.update({str(key): str(value) for key, value in clean.items()})
        try:
            return write_env_file(merged, self.env_path)
        except ConfigError as error:
            raise TenantStateError(str(error)) from None

    def forget(self, keys: list[str]) -> Path:
        """Remove variables from .env, leaving everything else untouched."""
        current = self.read_env()
        remaining = {key: value for key, value in current.items() if key not in set(keys)}
        if remaining == current:
            return self.env_path
        if not remaining:
            with contextlib.suppress(OSError):
                os.unlink(self.env_path)
            return self.env_path
        return write_env_file(remaining, self.env_path)

    # -- convenience accessors ---------------------------------------------

    def api_key(self, name: str) -> str | None:
        """Return a tenant's stored RAGFlow API key."""
        return self.secret(api_key_env(name))

    def app_password(self, name: str) -> str | None:
        """Return a tenant's stored Nextcloud app password."""
        return self.secret(app_password_env(name))

    def login_password(self, name: str) -> str | None:
        """Return a tenant's stored Nextcloud login password."""
        return self.secret(login_password_env(name))

    def forget_tenant(self, name: str) -> Path:
        """Drop every secret belonging to one tenant."""
        return self.forget(
            [api_key_env(name), app_password_env(name), login_password_env(name)]
        )


def _atomic_write(target: Path, text: str, *, mode: int) -> None:
    """Write text to target atomically with a restricted mode."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle_fd, temp_name = tempfile.mkstemp(prefix="." + target.name + ".", dir=str(target.parent))
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        with contextlib.suppress(OSError):
            os.chmod(temp_name, mode)
        os.replace(temp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise
    with contextlib.suppress(OSError):
        os.chmod(target, mode)
