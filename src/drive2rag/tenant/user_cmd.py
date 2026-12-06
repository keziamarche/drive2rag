"""The 'drive2rag user add' and 'drive2rag user remove' commands.

One call to 'user add' performs the whole five-minute onboarding that used to be
a hand-run shell script:

1. create the Nextcloud account in the family group, set its quota and issue a
   dedicated WebDAV app password;
2. create the member's private RAGFlow dataset (permission "me") with all four
   chat-LLM features disabled;
3. create a WebDAV connector bound to the internal Nextcloud URL, prove it with
   /connectors/webdav/test and bind it to the dataset;
4. do the same for the family-shared dataset (permission "team") over the
   /FamilyShared group share;
5. persist the identifiers in .drive2rag/tenants.json and the credentials in
   .env (mode 0600).

Every dependency is injectable, so the whole flow is unit tested against a fake
occ runner, a fake WebDAV client and an httpx.MockTransport for RAGFlow.

If RAGFlow has not issued an API key yet, 'user add' stops before touching
anything and prints the manual steps. It never writes to the RAGFlow database
and never prints a password.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from drive2rag.config import Drive2RagConfig
from drive2rag.tenant.nextcloud_occ import (
    DEFAULT_GROUP,
    NextcloudOCCAdapter,
    NextcloudOCCError,
    NextcloudWebDAVClient,
    validate_nextcloud_uid,
)
from drive2rag.tenant.ragflow_api import (
    Connector,
    Dataset,
    RAGFlowClient,
    RAGFlowError,
    disabled_chat_llm_parser_config,
)
from drive2rag.tenant.state import (
    TenantRecord,
    TenantStateError,
    TenantStore,
    api_key_env,
    app_password_env,
    login_password_env,
)

__all__ = [
    "FAMILY_DATASET_NAME",
    "FAMILY_FOLDER",
    "PERSONAL_FOLDER",
    "TenantAddReport",
    "TenantCommandError",
    "TenantRemoveReport",
    "add_tenant",
    "missing_api_key_message",
    "remove_tenant",
]

#: Member folders inside the Nextcloud home, created by Part 1 / the group share.
PERSONAL_FOLDER = "/Personal"
FAMILY_FOLDER = "/FamilyShared"

#: Shared RAGFlow dataset every member may query (team permission).
FAMILY_DATASET_NAME = "family_shared"

#: Dataset / connector name templates.
PERSONAL_DATASET_TEMPLATE = "{uid}_personal"
PERSONAL_CONNECTOR_TEMPLATE = "webdav_{uid}_personal"
FAMILY_CONNECTOR_TEMPLATE = "webdav_{uid}_family"


class TenantCommandError(RuntimeError):
    """Raised when a tenant command cannot complete safely."""


@dataclass(frozen=True)
class TenantAddReport:
    """Summary of one successful (or resumed) onboarding."""

    name: str
    nextcloud_username: str
    display_name: str
    quota: str
    personal_dataset_name: str
    personal_dataset_id: str
    personal_connector_id: str
    family_dataset_name: str = ""
    family_dataset_id: str = ""
    family_connector_id: str = ""
    warnings: tuple[str, ...] = ()
    secret_env_names: tuple[str, ...] = ()

    def lines(self) -> list[str]:
        """Render the human-readable summary (identifiers only, no secrets)."""
        rows = [
            "tenant        : " + self.name,
            "nextcloud     : " + self.nextcloud_username + " (quota " + self.quota + ")",
            "private dataset: " + self.personal_dataset_name + " [" + self.personal_dataset_id[:8] + "...]",
            "private connector: " + self.personal_connector_id[:8] + "...",
        ]
        if self.family_dataset_id:
            rows.append(
                "family dataset: "
                + self.family_dataset_name
                + " ["
                + self.family_dataset_id[:8]
                + "...]"
            )
            rows.append("family connector: " + self.family_connector_id[:8] + "...")
        if self.secret_env_names:
            rows.append(
                "credentials   : stored in .env (mode 0600) as "
                + ", ".join(self.secret_env_names)
            )
        for warning in self.warnings:
            rows.append("warning       : " + warning)
        return rows


@dataclass(frozen=True)
class TenantRemoveReport:
    """Summary of one off-boarding."""

    name: str
    nextcloud_action: str
    connectors_removed: tuple[str, ...] = ()
    datasets_removed: tuple[str, ...] = ()
    purged: bool = False
    warnings: tuple[str, ...] = ()

    def lines(self) -> list[str]:
        """Render the human-readable summary."""
        rows = [
            "tenant    : " + self.name,
            "nextcloud : " + self.nextcloud_action,
            "connectors removed: "
            + (", ".join(self.connectors_removed) if self.connectors_removed else "none"),
            "datasets removed  : "
            + (", ".join(self.datasets_removed) if self.datasets_removed else "none"),
            "purge data: " + ("yes" if self.purged else "no"),
        ]
        for warning in self.warnings:
            rows.append("warning   : " + warning)
        return rows


def missing_api_key_message(config: Drive2RagConfig, name: str) -> str:
    """Return the manual-key guidance shown when no RAGFlow key is available."""
    return (
        "drive2rag user add "
        + name
        + ": no RAGFlow API key available.\n"
        "RAGFlow has no public endpoint that creates a tenant account or signs an\n"
        "API key, so this one step stays manual by design (drive2rag never opens\n"
        "the RAGFlow database):\n"
        "  1. open the RAGFlow web UI: "
        + str(config.endpoints.ragflow_api_url)
        + "\n"
        "  2. register one account for '"
        + name
        + "' and sign in\n"
        "  3. Settings -> API Keys -> create a key and copy it\n"
        "  4. re-run: drive2rag user add "
        + name
        + " --ragflow-api-key <key>\n"
        "     (or export "
        + api_key_env(name)
        + "=... )\n"
        "Nothing has been changed yet."
    )


def _internal_dav_base(config: Drive2RagConfig, uid: str) -> str:
    """Return the internal WebDAV base URL for one member."""
    return config.endpoints.nextcloud_internal_url.rstrip("/") + "/" + uid


def _resolve_embedding_model(
    client: RAGFlowClient,
    config: Drive2RagConfig,
    warnings: list[str],
) -> str | None:
    """Return the embedding model reference to use for new datasets."""
    try:
        model_id = client.resolve_model_id(config.models.embed_model)
    except RAGFlowError as error:
        model_id = None
        warnings.append(
            "could not list embedding models ("
            + error.message
            + "); falling back to the composite reference"
        )
    if model_id:
        return model_id
    reference = RAGFlowClient.embedding_model_ref(config.models.embed_model)
    warnings.append(
        "embedding model "
        + repr(config.models.embed_model)
        + " is not registered for this tenant yet; using "
        + reference
        + " (register the TEI model in RAGFlow if dataset creation fails)"
    )
    return reference


def _ensure_dataset(
    client: RAGFlowClient,
    name: str,
    *,
    permission: str,
    embedding_model: str | None,
    warnings: list[str],
) -> Dataset:
    """Return an existing dataset with this name or create it."""
    existing = client.find_dataset(name)
    if existing is not None:
        if existing.permission and existing.permission != permission:
            warnings.append(
                "dataset "
                + name
                + " already exists with permission "
                + repr(existing.permission)
                + ", leaving it untouched"
            )
        else:
            warnings.append("reusing existing dataset " + name)
        return existing
    return client.create_dataset(
        name,
        permission=permission,
        embedding_model=embedding_model,
        parser_config=disabled_chat_llm_parser_config(),
    )


def _ensure_connector(
    client: RAGFlowClient,
    name: str,
    *,
    base_url: str,
    username: str,
    password: str,
    remote_path: str,
    excluded_paths: Any,
    warnings: list[str],
) -> Connector:
    """Return an existing connector with this name or create it."""
    existing = client.find_connector(name)
    if existing is not None:
        warnings.append("reusing existing connector " + name)
        return existing
    return client.create_webdav_connector(
        name,
        base_url=base_url,
        username=username,
        password=password,
        remote_path=remote_path,
        excluded_paths=excluded_paths,
        sync_deleted_files=True,
    )


def _bind_connector(
    client: RAGFlowClient,
    dataset: Dataset,
    connector: Connector,
    *,
    base_url: str,
    username: str,
    password: str,
    remote_path: str,
) -> None:
    """Prove the WebDAV settings with /test and then bind the connector."""
    client.test_webdav_connector(
        connector_id=connector.id,
        base_url=base_url,
        username=username,
        password=password,
        remote_path=remote_path,
    )
    client.bind_connector(dataset.id, connector.id)


def add_tenant(
    config: Drive2RagConfig,
    workdir: str | os.PathLike[str],
    name: str,
    *,
    quota: str = "10G",
    api_key: str | None = None,
    display_name: str | None = None,
    email: str | None = None,
    family_dataset: bool = True,
    occ: Any = None,
    client: RAGFlowClient | None = None,
    store: TenantStore | None = None,
    webdav_factory: Callable[[Drive2RagConfig, str, str], Any] | None = None,
    environ: Mapping[str, str] | None = None,
    sync_wait: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> TenantAddReport:
    """Provision one tenant end to end."""
    uid = validate_nextcloud_uid(name)
    tenants = store if store is not None else TenantStore(workdir)
    record = tenants.get(uid)
    if record is not None and record.complete:
        raise TenantCommandError(
            "tenant "
            + uid
            + " is already provisioned; run 'drive2rag user remove "
            + uid
            + "' first"
        )
    environment = environ if environ is not None else os.environ
    resolved_key = (
        (api_key or "").strip()
        or str(environment.get("RAGFLOW_USER_API_KEY") or "").strip()
        or (tenants.api_key(uid) or "")
    )
    if not resolved_key:
        raise TenantCommandError(missing_api_key_message(config, uid))

    occ_adapter = occ if occ is not None else NextcloudOCCAdapter()
    ragflow = client if client is not None else RAGFlowClient(
        config.endpoints.ragflow_api_url, resolved_key
    )
    factory = webdav_factory if webdav_factory is not None else _default_webdav_factory
    warnings: list[str] = []
    try:
        # -- Nextcloud account ------------------------------------------------
        if record is None:
            occ_adapter.ensure_group(DEFAULT_GROUP)
            if occ_adapter.user_exists(uid):
                raise TenantCommandError(
                    "Nextcloud account "
                    + uid
                    + " already exists but drive2rag has no state for it; "
                    "refusing to adopt a foreign account (delete it with occ or "
                    "pick another name)"
                )
            created = occ_adapter.create_user(
                uid, display_name=display_name, email=email
            )
            login_password = created.password
            app_password = occ_adapter.create_app_password(uid, login_password)
            shown_name = created.display_name
            record = TenantRecord(
                name=uid,
                nextcloud_username=uid,
                display_name=shown_name,
                email=email or "",
            )
            tenants.upsert(record)
        else:
            login_password = tenants.login_password(uid) or ""
            app_password = tenants.app_password(uid) or ""
            if not app_password:
                if not login_password:
                    raise TenantCommandError(
                        "tenant "
                        + uid
                        + " has an incomplete state file and no stored login "
                        "password; run 'drive2rag user remove "
                        + uid
                        + "' and add it again"
                    )
                app_password = occ_adapter.create_app_password(uid, login_password)
            shown_name = record.display_name

        quota_value = occ_adapter.set_quota(uid, quota)

        if webdav_factory is not None:
            webdav = factory(config, uid, app_password)
        else:
            webdav = NextcloudWebDAVClient(
                _host_dav_base(config, uid), username=uid, password=app_password
            )
        try:
            webdav.ensure_directory(PERSONAL_FOLDER)
            if not webdav.exists(FAMILY_FOLDER):
                warnings.append(
                    FAMILY_FOLDER
                    + " is not visible to "
                    + uid
                    + "; run 'drive2rag up' so the family group share exists"
                )
        finally:
            closer = getattr(webdav, "close", None)
            if callable(closer):
                closer()

        # -- RAGFlow datasets and connectors ---------------------------------
        model_ref = _resolve_embedding_model(ragflow, config, warnings)
        personal_name = PERSONAL_DATASET_TEMPLATE.format(uid=uid)
        if record.personal_dataset_id:
            personal = Dataset(
                id=record.personal_dataset_id,
                name=record.personal_dataset_name or personal_name,
                permission="me",
                chunk_method="naive",
                embedding_model=model_ref or "",
            )
        else:
            personal = _ensure_dataset(
                ragflow,
                personal_name,
                permission="me",
                embedding_model=model_ref,
                warnings=warnings,
            )
            record.personal_dataset_name = personal.name
            record.personal_dataset_id = personal.id
            record.stage = "datasets"
            tenants.upsert(record)
        personal_connector = _ensure_connector(
            ragflow,
            PERSONAL_CONNECTOR_TEMPLATE.format(uid=uid),
            base_url=_internal_dav_base(config, uid),
            username=uid,
            password=app_password,
            remote_path=PERSONAL_FOLDER,
            excluded_paths=config.sync.excluded_paths,
            warnings=warnings,
        )
        _bind_connector(
            ragflow,
            personal,
            personal_connector,
            base_url=_internal_dav_base(config, uid),
            username=uid,
            password=app_password,
            remote_path=PERSONAL_FOLDER,
        )
        record.personal_connector_id = personal_connector.id

        family_dataset_id = ""
        family_connector_id = ""
        family_name = ""
        if family_dataset:
            family_name = FAMILY_DATASET_NAME
            family = _ensure_dataset(
                ragflow,
                family_name,
                permission="team",
                embedding_model=model_ref,
                warnings=warnings,
            )
            family_connector = _ensure_connector(
                ragflow,
                FAMILY_CONNECTOR_TEMPLATE.format(uid=uid),
                base_url=_internal_dav_base(config, uid),
                username=uid,
                password=app_password,
                remote_path=FAMILY_FOLDER,
                excluded_paths=config.sync.excluded_paths,
                warnings=warnings,
            )
            _bind_connector(
                ragflow,
                family,
                family_connector,
                base_url=_internal_dav_base(config, uid),
                username=uid,
                password=app_password,
                remote_path=FAMILY_FOLDER,
            )
            family_dataset_id = family.id
            family_connector_id = family_connector.id
            record.family_dataset_name = family.name
            record.family_dataset_id = family.id
            record.family_connector_id = family_connector.id

        if sync_wait > 0:
            for connector in (personal_connector,):
                try:
                    ragflow.wait_for_sync(
                        connector.id, timeout=float(sync_wait), sleep=sleep
                    )
                except RAGFlowError as error:
                    warnings.append(
                        "could not read sync status for "
                        + connector.name
                        + ": "
                        + error.message
                    )

        record.quota = quota_value
        record.stage = "complete"
        tenants.upsert(record)
        tenants.set_secrets(
            {
                api_key_env(uid): resolved_key,
                app_password_env(uid): app_password,
                login_password_env(uid): login_password,
            }
        )
    finally:
        if client is None:
            ragflow.close()

    return TenantAddReport(
        name=uid,
        nextcloud_username=uid,
        display_name=shown_name,
        quota=quota_value,
        personal_dataset_name=record.personal_dataset_name,
        personal_dataset_id=record.personal_dataset_id,
        personal_connector_id=record.personal_connector_id,
        family_dataset_name=record.family_dataset_name,
        family_dataset_id=family_dataset_id,
        family_connector_id=family_connector_id,
        warnings=tuple(warnings),
        secret_env_names=(
            api_key_env(uid),
            app_password_env(uid),
            login_password_env(uid),
        ),
    )


def _host_dav_base(config: Drive2RagConfig, uid: str) -> str:
    """Return the published WebDAV base URL used for the folder checks."""
    return (
        "http://127.0.0.1:"
        + str(config.stack.nextcloud_http_port)
        + "/remote.php/dav/files/"
        + uid
    )


def _default_webdav_factory(
    config: Drive2RagConfig, uid: str, app_password: str
) -> NextcloudWebDAVClient:
    return NextcloudWebDAVClient(
        _host_dav_base(config, uid), username=uid, password=app_password
    )


def remove_tenant(
    config: Drive2RagConfig,
    workdir: str | os.PathLike[str],
    name: str,
    *,
    purge_data: bool = False,
    occ: Any = None,
    client: RAGFlowClient | None = None,
    store: TenantStore | None = None,
    confirm: Callable[[str], bool] | None = None,
    environ: Mapping[str, str] | None = None,
) -> TenantRemoveReport:
    """Off-board one tenant.

    The default keeps the documents and only stops the flow: connectors are
    removed, the account is disabled. --purge-data also deletes the private
    dataset and the Nextcloud account (the shared family dataset is left alone
    because other members depend on it).
    """
    uid = validate_nextcloud_uid(name)
    tenants = store if store is not None else TenantStore(workdir)
    try:
        record = tenants.require(uid)
    except TenantStateError as error:
        raise TenantCommandError(str(error)) from None

    if purge_data and confirm is not None:
        question = (
            "Delete "
            + uid
            + "'s Nextcloud account and private dataset? This cannot be undone."
        )
        if not confirm(question):
            raise TenantCommandError("off-boarding cancelled; nothing was changed")

    environment = environ if environ is not None else os.environ
    key = (tenants.api_key(uid) or "").strip() or str(
        environment.get("RAGFLOW_USER_API_KEY") or ""
    ).strip()
    warnings: list[str] = []
    connectors_removed: list[str] = []
    datasets_removed: list[str] = []

    ragflow: RAGFlowClient | None = client
    owned_client = False
    if ragflow is None and key:
        ragflow = RAGFlowClient(config.endpoints.ragflow_api_url, key)
        owned_client = True
    try:
        if ragflow is not None:
            dataset_ids = [
                item
                for item in (record.personal_dataset_id, record.family_dataset_id)
                if item
            ]
            for dataset_id in dataset_ids:
                try:
                    ragflow.update_dataset_connectors(dataset_id, [])
                except RAGFlowError as error:
                    warnings.append(
                        "could not unbind connectors from dataset "
                        + dataset_id[:8]
                        + ": "
                        + error.message
                    )
            connector_ids = [
                item
                for item in (record.personal_connector_id, record.family_connector_id)
                if item
            ]
            if not connector_ids:
                try:
                    prefixes = (
                        PERSONAL_CONNECTOR_TEMPLATE.format(uid=uid),
                        FAMILY_CONNECTOR_TEMPLATE.format(uid=uid),
                    )
                    connector_ids = [
                        item.id
                        for item in ragflow.list_connectors()
                        if item.name in prefixes
                    ]
                except RAGFlowError as error:
                    warnings.append("could not list connectors: " + error.message)
            for connector_id in connector_ids:
                try:
                    ragflow.delete_connector(connector_id)
                    connectors_removed.append(connector_id)
                except RAGFlowError as error:
                    warnings.append(
                        "could not delete connector "
                        + connector_id[:8]
                        + ": "
                        + error.message
                    )
            if purge_data and record.personal_dataset_id:
                try:
                    ragflow.delete_datasets([record.personal_dataset_id])
                    datasets_removed.append(record.personal_dataset_id)
                except RAGFlowError as error:
                    warnings.append(
                        "could not delete private dataset: " + error.message
                    )
            if purge_data and record.family_dataset_id:
                warnings.append(
                    "family dataset "
                    + record.family_dataset_name
                    + " was kept: it is shared with the other members"
                )
        else:
            warnings.append(
                "no RAGFlow API key available for "
                + uid
                + "; connectors and datasets were left untouched"
            )

        occ_adapter = occ if occ is not None else NextcloudOCCAdapter()
        if purge_data:
            occ_adapter.delete_user(uid)
            nextcloud_action = "deleted (account and files)"
        else:
            occ_adapter.disable_user(uid)
            nextcloud_action = "disabled"
    finally:
        if owned_client and ragflow is not None:
            ragflow.close()

    tenants.forget_tenant(uid)
    tenants.drop(uid)
    return TenantRemoveReport(
        name=uid,
        nextcloud_action=nextcloud_action,
        connectors_removed=tuple(connectors_removed),
        datasets_removed=tuple(datasets_removed),
        purged=bool(purge_data),
        warnings=tuple(warnings),
    )
