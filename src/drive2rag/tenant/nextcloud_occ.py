"""Nextcloud administration for drive2rag tenants.

Part 2 drives Nextcloud through two official surfaces only:

* occ inside the running container, executed as
  `docker exec -u www-data <container> php occ ...`. That is the same interface
  a human administrator uses; drive2rag never opens the Nextcloud database or
  edits its configuration files.
* WebDAV (/remote.php/dav/files/<uid>) for the two things occ cannot express:
  creating the member folder and confirming that the group share is actually
  visible to the member.

Both surfaces are injectable. Tests pass a fake command runner and an
httpx.MockTransport, so this module runs fully offline.

Credential handling
-------------------
A generated login password reaches occ through the process environment
(NC_PASS / OC_PASS) using `docker exec -e NC_PASS ...`: docker copies the value
from the client environment, so the secret never appears in argv, in a log line
or in an exception message. App passwords are read from occ output and handed
back to the caller; this module never prints a credential.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from drive2rag.infra.templates import generate_secret

__all__ = [
    "APP_PASSWORD_NAME",
    "DEFAULT_GROUP",
    "DEFAULT_NEXTCLOUD_CONTAINER",
    "CommandResult",
    "CreatedUser",
    "NextcloudOCCAdapter",
    "NextcloudOCCError",
    "NextcloudWebDAVClient",
    "OccCommandRunner",
    "SubprocessOccRunner",
    "WebDAVResponse",
    "validate_nextcloud_uid",
]

#: Container name rendered by `drive2rag init` (Part 1 templates).
DEFAULT_NEXTCLOUD_CONTAINER = "nextcloud"

#: Group every member joins; `drive2rag up` creates it and shares /FamilyShared.
DEFAULT_GROUP = "family"

#: Name of the WebDAV app password issued for the RAGFlow sync connector.
APP_PASSWORD_NAME = "drive2rag-webdav"

OCC_TIMEOUT = 180.0

#: Nextcloud app passwords are long alphanumeric tokens (>= 60 characters).
_APP_PASSWORD_RE = re.compile(r"^[A-Za-z0-9]{60,}$")

#: Tenant names double as Nextcloud uids, so they must stay boring.
_UID_RE = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")


class NextcloudOCCError(RuntimeError):
    """Raised when an occ command or a WebDAV call cannot be completed."""


def validate_nextcloud_uid(name: str) -> str:
    """Return a validated tenant name that is safe to use as a Nextcloud uid."""
    if not isinstance(name, str):
        raise NextcloudOCCError("tenant name must be a string")
    candidate = name.strip().lower()
    if not _UID_RE.match(candidate):
        raise NextcloudOCCError(
            "invalid tenant name " + repr(name) + ": use 2-32 characters, start "
            "with a letter, then lowercase letters, digits, '-' or '_'"
        )
    return candidate


@dataclass(frozen=True)
class CommandResult:
    """Outcome of one external command."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        """Return True when the command exited with status 0."""
        return self.returncode == 0

    def detail(self) -> str:
        """Return a short failure detail (the caller redacts it before logging)."""
        text = (self.stderr or self.stdout or "").strip()
        return text.splitlines()[-1] if text else "exit code " + str(self.returncode)


class OccCommandRunner(Protocol):
    """Minimal command runner protocol; tests substitute a fake."""

    def run(
        self,
        argv: Sequence[str],
        *,
        check: bool = True,
        timeout: float | None = None,
        input_text: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult: ...


class SubprocessOccRunner:
    """Run docker/occ commands through subprocess, capturing text output."""

    def run(
        self,
        argv: Sequence[str],
        *,
        check: bool = True,
        timeout: float | None = None,
        input_text: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        environment = None
        if env:
            environment = dict(os.environ)
            environment.update({str(key): str(value) for key, value in env.items()})
        completed = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout,
            input=input_text,
            env=environment,
        )
        result = CommandResult(
            argv=tuple(argv),
            returncode=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
        )
        if check and not result.ok:
            raise NextcloudOCCError(
                "Nextcloud command failed: "
                + " ".join(_redact_argv(result.argv))
                + " ("
                + _redact_text(result.detail())
                + ")"
            )
        return result


@dataclass(frozen=True)
class CreatedUser:
    """Outcome of `occ user:add` plus the generated login password."""

    uid: str
    password: str
    display_name: str


@dataclass(frozen=True)
class WebDAVResponse:
    """One WebDAV response, trimmed down to what drive2rag needs."""

    method: str
    path: str
    status_code: int

    @property
    def ok(self) -> bool:
        """Return True for a 2xx response."""
        return 200 <= self.status_code < 300


_SECRET_LIKE_RE = re.compile(r"[A-Za-z0-9!#%+_.,=-]{24,}")


def _redact_text(text: str) -> str:
    """Replace long token-like runs so failures never echo a secret."""
    return _SECRET_LIKE_RE.sub("<redacted>", text)


def _redact_argv(argv: Sequence[str]) -> list[str]:
    """Hide anything that follows an env flag before it reaches a message."""
    redacted: list[str] = []
    hide_next = False
    for item in argv:
        if hide_next:
            redacted.append("***")
            hide_next = False
            continue
        if item in ("-e", "--env"):
            redacted.append(item)
            hide_next = True
            continue
        redacted.append(_redact_text(item))
    return redacted


def _parse_json_payload(text: str) -> Any:
    """Parse a JSON document, tolerating a leading occ notice line."""
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        for line in cleaned.splitlines():
            line = line.strip()
            if line.startswith("{") or line.startswith("["):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
    return None


class NextcloudOCCAdapter:
    """Drive one Nextcloud container through its official occ interface."""

    def __init__(
        self,
        *,
        container: str = DEFAULT_NEXTCLOUD_CONTAINER,
        runner: OccCommandRunner | None = None,
        timeout: float = OCC_TIMEOUT,
        password_factory: Any = generate_secret,
    ) -> None:
        self.container = container
        self.runner = runner if runner is not None else SubprocessOccRunner()
        self.timeout = timeout
        self.password_factory = password_factory

    # -- low level ----------------------------------------------------------

    def occ_argv(self, *args: str, env: Mapping[str, str] | None = None) -> list[str]:
        """Build the `docker exec` argv for one occ invocation.

        Only the names of environment variables are placed in argv: docker
        copies their values from the client environment, so passwords never
        show up in a process listing.
        """
        argv = ["docker", "exec"]
        for key in (env or {}):
            argv.extend(["-e", key])
        argv.extend(["-u", "www-data", self.container, "php", "occ"])
        argv.extend(args)
        return argv

    def _occ(
        self,
        *args: str,
        check: bool = True,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        input_text: str | None = None,
    ) -> CommandResult:
        argv = self.occ_argv(*args, env=env)
        return self.runner.run(
            argv,
            check=check,
            timeout=timeout if timeout is not None else self.timeout,
            env=env,
            input_text=input_text,
        )

    # -- users --------------------------------------------------------------

    def list_users(self) -> dict[str, Any]:
        """Return the `occ user:list --output=json` mapping."""
        result = self._occ("user:list", "--output=json", check=False)
        if not result.ok:
            raise NextcloudOCCError(
                "cannot list Nextcloud users: " + _redact_text(result.detail())
            )
        payload = _parse_json_payload(result.stdout)
        if payload is None:
            raise NextcloudOCCError("occ user:list did not return JSON")
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, list):
            return {str(item): None for item in payload}
        raise NextcloudOCCError("occ user:list returned an unexpected shape")

    def user_exists(self, uid: str) -> bool:
        """Return True when the Nextcloud account exists."""
        return uid in self.list_users()

    def create_user(
        self,
        uid: str,
        *,
        display_name: str | None = None,
        groups: Sequence[str] = (DEFAULT_GROUP,),
        email: str | None = None,
        password: str | None = None,
    ) -> CreatedUser:
        """Create a Nextcloud account with a generated password.

        The password is passed through NC_PASS / OC_PASS in the docker client
        environment and never appears in argv.
        """
        uid = validate_nextcloud_uid(uid)
        login_password = password if password is not None else str(self.password_factory())
        shown_name = (display_name or uid).strip() or uid
        args = ["user:add", "--password-from-env", "--display-name", shown_name]
        for group in groups:
            if group:
                args.extend(["--group", str(group)])
        if email:
            args.extend(["--email", str(email)])
        args.append(uid)
        env = {"NC_PASS": login_password, "OC_PASS": login_password}
        self._occ(*args, env=env, input_text="")
        if not self.user_exists(uid):
            raise NextcloudOCCError(
                "occ user:add reported success but " + uid + " is missing from user:list"
            )
        return CreatedUser(uid=uid, password=login_password, display_name=shown_name)

    def ensure_group(self, group: str = DEFAULT_GROUP) -> bool:
        """Create a group if needed; return True when it exists afterwards."""
        result = self._occ("group:add", group, check=False)
        if result.ok:
            return True
        listing = self._occ("group:list", "--output=json", check=False)
        if listing.ok:
            payload = _parse_json_payload(listing.stdout)
            if isinstance(payload, dict) and group in payload:
                return True
            if isinstance(payload, list):
                for item in payload:
                    if isinstance(item, str) and item == group:
                        return True
                    if isinstance(item, dict) and item.get("name") == group:
                        return True
        raise NextcloudOCCError(
            "cannot create Nextcloud group "
            + group
            + ": "
            + _redact_text(result.detail())
        )

    def set_quota(self, uid: str, quota: str) -> str:
        """Set and read back the file quota of one account."""
        value = str(quota).strip()
        if not re.match(r"^[0-9]+(?:\.[0-9]+)?[KMGTP]?B?$", value, re.IGNORECASE):
            raise NextcloudOCCError(
                "invalid quota " + repr(quota) + ": use a value such as 10G or 512MB"
            )
        self._occ("user:setting", uid, "files", "quota", value)
        readback = self.get_quota(uid)
        if readback != value:
            raise NextcloudOCCError(
                "quota read-back mismatch for "
                + uid
                + ": expected "
                + value
                + ", got "
                + (readback if readback else "<empty>")
            )
        return value

    def get_quota(self, uid: str) -> str:
        """Return the configured file quota (empty string when unset)."""
        result = self._occ("user:setting", uid, "files", "quota", check=False)
        if not result.ok:
            return ""
        return "".join(result.stdout.split())

    def get_display_name(self, uid: str) -> str:
        """Return the display name of one account (uid when unset)."""
        result = self._occ("user:setting", uid, "core", "display_name", check=False)
        if not result.ok:
            return uid
        value = result.stdout.strip()
        return value or uid

    # -- app passwords ------------------------------------------------------

    def create_app_password(
        self,
        uid: str,
        login_password: str,
        *,
        name: str = APP_PASSWORD_NAME,
    ) -> str:
        """Issue a dedicated WebDAV app password and return it without printing it."""
        result = self._occ(
            "user:auth-tokens:add",
            uid,
            "--name=" + name,
            "--password-from-env",
            "--no-warnings",
            "-n",
            env={"NC_PASS": login_password, "OC_PASS": login_password},
            input_text="",
        )
        token = _extract_app_password(result.stdout)
        if token is None:
            raise NextcloudOCCError("occ did not return a usable app password for " + uid)
        return token

    # -- deactivation / removal --------------------------------------------

    def disable_user(self, uid: str) -> bool:
        """Disable an account; return True when it is disabled afterwards."""
        result = self._occ("user:disable", uid, check=False)
        if result.ok:
            return True
        lowered = (result.stderr or result.stdout or "").lower()
        if "already disabled" in lowered:
            return True
        raise NextcloudOCCError(
            "cannot disable " + uid + ": " + _redact_text(result.detail())
        )

    def enable_user(self, uid: str) -> bool:
        """Re-enable a disabled account."""
        result = self._occ("user:enable", uid, check=False)
        if result.ok:
            return True
        lowered = (result.stderr or result.stdout or "").lower()
        if "already enabled" in lowered:
            return True
        raise NextcloudOCCError(
            "cannot enable " + uid + ": " + _redact_text(result.detail())
        )

    def delete_user(self, uid: str) -> bool:
        """Delete an account and its files; irreversible."""
        result = self._occ("user:delete", uid, check=False)
        if result.ok:
            return True
        if not self.user_exists(uid):
            return True
        raise NextcloudOCCError(
            "cannot delete " + uid + ": " + _redact_text(result.detail())
        )

    # -- container level helper used by doctor -----------------------------

    def container_running(self) -> bool:
        """Return True when the Nextcloud container is running."""
        result = self.runner.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", self.container],
            check=False,
        )
        return result.ok and result.stdout.strip().lower() == "true"


def _extract_app_password(stdout: str) -> str | None:
    """Return the app password printed by occ, or None when absent.

    Nextcloud prints "Created new app password: <token>"; older builds print
    only the token on the last line. Both are accepted, and nothing is returned
    unless the token looks like a real app password.
    """
    lines = [item.strip() for item in stdout.splitlines() if item.strip()]
    for line in reversed(lines):
        parts = line.split()
        candidate = parts[-1] if parts else ""
        if _APP_PASSWORD_RE.match(candidate):
            return candidate
    return None


class NextcloudWebDAVClient:
    """Minimal WebDAV client for member folders and share checks.

    Only the verbs drive2rag needs are implemented: MKCOL (create a folder) and
    PROPFIND (existence). An httpx.MockTransport can be injected for offline
    tests.
    """

    def __init__(
        self,
        base_url: str,
        *,
        username: str,
        password: str,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            auth=(username, password),
            transport=transport,
            timeout=timeout,
            follow_redirects=False,
        )

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> "NextcloudWebDAVClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- requests -----------------------------------------------------------

    def _path(self, path: str) -> str:
        cleaned = str(path).strip()
        if cleaned in ("", "/"):
            return "/"
        return "/" + cleaned.lstrip("/").rstrip("/")

    def propfind(self, path: str = "/", *, depth: int = 0) -> WebDAVResponse:
        """Send a PROPFIND request and return the response status."""
        target = self._path(path)
        try:
            response = self._client.request(
                "PROPFIND", target, headers={"Depth": str(depth)}
            )
        except httpx.HTTPError as error:
            raise NextcloudOCCError(
                "Nextcloud WebDAV is not reachable: " + type(error).__name__
            ) from None
        return WebDAVResponse("PROPFIND", target, response.status_code)

    def mkcol(self, path: str) -> WebDAVResponse:
        """Create a collection (folder) with MKCOL."""
        target = self._path(path)
        try:
            response = self._client.request("MKCOL", target)
        except httpx.HTTPError as error:
            raise NextcloudOCCError(
                "Nextcloud WebDAV is not reachable: " + type(error).__name__
            ) from None
        return WebDAVResponse("MKCOL", target, response.status_code)

    def exists(self, path: str) -> bool:
        """Return True when the collection exists (PROPFIND 207)."""
        return self.propfind(path).status_code == 207

    def ensure_directory(self, path: str) -> bool:
        """Create a folder, treating "already exists" as success."""
        response = self.mkcol(path)
        if response.status_code in (201, 405):
            return True
        if response.status_code == 409:
            raise NextcloudOCCError(
                "cannot create " + self._path(path) + ": parent collection is missing"
            )
        raise NextcloudOCCError(
            "cannot create "
            + self._path(path)
            + ": MKCOL returned HTTP "
            + str(response.status_code)
        )
