"""Cloud providers (Build 3) — one class per provider, one injected transport.

A provider never opens a socket itself. It talks through ``transport``, an
object with the small interface documented on ``CloudTransport``. The
default transport (``NoLiveTransport``) raises ``CloudNotConnectedError``
before any network access, so:
- the Linux sandbox can never make a real request,
- a machine with no network gets a clear "not connected" state, not a hang,
- tests use ``FakeCloudProvider`` / ``FakeTransport`` with fixture metadata.

Live transports (OAuth in the system browser + HTTPS calls to the provider's
API) are a Windows-runtime concern and are NOT in this build; when they are
added they must implement ``CloudTransport`` and nothing else in this
package changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from mitodam.cloud.models import (
    AdminConsentRequiredError,
    CloudError,
    CloudItem,
    CloudNotConnectedError,
    ProviderId,
)


class CloudTransport(Protocol):
    """The only network surface a provider may use. A live implementation
    performs OAuth-authenticated HTTPS calls to the provider's API."""

    def list_items(self, *, delta_token: str | None = None) -> tuple[list[CloudItem], str | None]: ...
    def download(self, item: CloudItem, dest_path: str) -> str: ...
    def move_item(self, item: CloudItem, new_parent_id: str | None, new_name: str | None = None) -> CloudItem: ...
    def create_album(self, name: str) -> str: ...
    def revoke(self) -> None: ...


class NoLiveTransport:
    """Default transport: no OAuth session, no network. Every call raises
    before a socket is opened."""

    def list_items(self, *, delta_token: str | None = None):  # type: ignore[no-untyped-def]
        raise CloudNotConnectedError(
            "No cloud account is connected. Connect in Settings first — "
            "MitoDAM never contacts a provider until you turn it on."
        )

    def download(self, item, dest_path):  # type: ignore[no-untyped-def]
        raise CloudNotConnectedError("No cloud account is connected.")

    def move_item(self, item, new_parent_id, new_name=None):  # type: ignore[no-untyped-def]
        raise CloudNotConnectedError("No cloud account is connected.")

    def create_album(self, name):  # type: ignore[no-untyped-def]
        raise CloudNotConnectedError("No cloud account is connected.")

    def revoke(self) -> None:
        raise CloudNotConnectedError("No cloud account is connected.")


@dataclass
class ProviderInfo:
    provider_id: ProviderId
    display_name: str
    api_base: str
    read_scopes: tuple[str, ...]
    write_scopes: tuple[str, ...]
    hash_kind: str  # provider content-hash algorithm, "" when none is exposed
    supports_folders: bool
    supports_delta: bool
    supports_albums: bool
    # Honest live-API note, recorded from the plan (§1.1–1.4).
    live_note: str


class CloudProvider:
    """Base provider: metadata-first listing, on-demand download, journaled
    moves. Subclasses only declare their identity/scopes/limits."""

    info: ProviderInfo

    def __init__(self, transport: CloudTransport | None = None) -> None:
        self._transport: CloudTransport = transport or NoLiveTransport()

    @property
    def provider_id(self) -> ProviderId:
        return self.info.provider_id

    def list_metadata(self, *, delta_token: str | None = None) -> tuple[list[CloudItem], str | None]:
        items, next_token = self._transport.list_items(delta_token=delta_token)
        return items, next_token

    def download_to_temp(self, item: CloudItem, dest_path: str) -> str:
        """Download one item to a temp file for a user-requested action
        (visual check / EXIF repair). The caller must delete the temp file
        after use — it is never kept as a second library."""
        return self._transport.download(item, dest_path)

    def move_item(self, item: CloudItem, new_parent_id: str | None, new_name: str | None = None) -> CloudItem:
        if not self.info.supports_folders and new_parent_id is not None:
            raise CloudError(
                f"{self.info.display_name} has no folders — sorting is "
                "virtual in MitoDAM, plus albums where the provider offers them."
            )
        return self._transport.move_item(item, new_parent_id, new_name)

    def create_album(self, name: str) -> str:
        if not self.info.supports_albums:
            raise CloudError(f"{self.info.display_name} does not offer albums.")
        return self._transport.create_album(name)

    def revoke(self) -> None:
        self._transport.revoke()


class GooglePhotosProvider(CloudProvider):
    info = ProviderInfo(
        provider_id=ProviderId.GOOGLE_PHOTOS,
        display_name="Google Photos",
        api_base="https://photoslibrary.googleapis.com/v1",
        read_scopes=("https://www.googleapis.com/auth/photoslibrary.readonly",),
        write_scopes=("https://www.googleapis.com/auth/photoslibrary.appendonly",),
        hash_kind="",  # Google Photos exposes no stable content hash.
        supports_folders=False,  # No folders in Google Photos — albums only.
        supports_delta=False,
        supports_albums=True,
        live_note=(
            "Picker API is the current user-selection path (user picks items "
            "in Google's picker; MitoDAM receives only the picked items). "
            "Library API listing is restricted since the 2025 changes — do "
            "NOT design for a silent full-library listing. If full-library "
            "listing is not available, the honest product is Picker for bulk "
            "import plus Google Drive as the full-library path."
        ),
    )
    # The Picker flow means listing is user-selected, never silent.
    requires_picker: bool = True

    def list_metadata(self, *, delta_token: str | None = None):
        # A silent full-library listing is not claimed for Google Photos.
        raise CloudError(
            "Google Photos listing uses the Picker API: the user picks items "
            "in Google's picker and MitoDAM receives only the picked items. "
            "Use list_picked_metadata() with a Picker session instead."
        )

    def list_picked_metadata(self, picked_items: list[CloudItem]) -> list[CloudItem]:
        """Catalogue the items the user picked in Google's Picker UI."""
        return list(picked_items)


class GoogleDriveProvider(CloudProvider):
    info = ProviderInfo(
        provider_id=ProviderId.GOOGLE_DRIVE,
        display_name="Google Drive",
        api_base="https://www.googleapis.com/drive/v3",
        read_scopes=("https://www.googleapis.com/auth/drive.readonly",),
        write_scopes=("https://www.googleapis.com/auth/drive.file",),
        hash_kind="md5",  # Drive exposes md5Checksum for many files.
        supports_folders=True,
        supports_delta=True,
        supports_albums=False,
        live_note=(
            "Drive API v3: files.list + changes.list for incremental sync. "
            "Physical moves are files.update (add/remove parents), journaled, "
            "with a move-back rollback. Google-native files (Docs/Sheets) are "
            "not photos and are excluded from the photo pipeline."
        ),
    )


class OneDriveProvider(CloudProvider):
    info = ProviderInfo(
        provider_id=ProviderId.ONEDRIVE_PERSONAL,
        display_name="OneDrive",
        api_base="https://graph.microsoft.com/v1.0",
        read_scopes=("Files.Read", "offline_access"),
        write_scopes=("Files.ReadWrite", "offline_access"),
        hash_kind="quickXorHash",  # Graph file.hashes.quickXorHash.
        supports_folders=True,
        supports_delta=True,
        supports_albums=False,
        live_note=(
            "Microsoft Graph: /me/drive, /delta for incremental sync, paged "
            "at ~200 items. Personal and organisation drives are separate "
            "connections. Never request Files.ReadWrite.All or Mail/Calendar."
        ),
    )

    def __init__(
        self,
        transport: CloudTransport | None = None,
        *,
        organisation: bool = False,
        tenant_id: str | None = None,
    ) -> None:
        super().__init__(transport)
        self.organisation = organisation
        self.tenant_id = tenant_id
        if organisation:
            self.info = ProviderInfo(
                provider_id=ProviderId.ONEDRIVE_ORGANISATION,
                display_name="OneDrive for work / school",
                api_base=self.info.api_base,
                read_scopes=self.info.read_scopes,
                write_scopes=self.info.write_scopes,
                hash_kind=self.info.hash_kind,
                supports_folders=True,
                supports_delta=True,
                supports_albums=False,
                live_note=(
                    "Entra ID tenant: user consent if the tenant allows it, "
                    "admin consent if the tenant requires it. MitoDAM must "
                    "detect the admin-consent-required error and show the "
                    "exact permission list with a copyable admin-consent "
                    "request, not a generic failure."
                ),
            )

    def raise_admin_consent_required(self) -> None:
        """Call when the Graph sign-in returns AADSTS65001 / the tenant
        blocks user consent. Surfaces the exact scopes, never a generic
        'sign-in failed' message."""
        raise AdminConsentRequiredError(self.info.display_name, self.info.read_scopes)


@dataclass
class FakeTransport:
    """In-memory transport for sandbox tests: fixture metadata, no network,
    no accounts. Downloads write a small marker file so the caller can
    verify the temp file exists and then delete it."""

    items: list[CloudItem] = field(default_factory=list)
    moved: list[tuple[str, str | None]] = field(default_factory=list)
    albums: list[str] = field(default_factory=list)
    revoked: bool = False
    # Delta simulation: each list_items call returns the items added since
    # the last call, keyed by a token that is just the count so far.
    _listed_up_to: int = 0

    def list_items(self, *, delta_token: str | None = None):
        if delta_token is None:
            self._listed_up_to = len(self.items)
            return list(self.items), str(len(self.items))
        start = int(delta_token)
        new_items = self.items[start:]
        self._listed_up_to = len(self.items)
        return list(new_items), str(len(self.items))

    def download(self, item: CloudItem, dest_path: str) -> str:
        with open(dest_path, "wb") as fh:
            fh.write(f"FAKE-DOWNLOAD:{item.provider.value}:{item.item_id}".encode())
        return dest_path

    def move_item(self, item: CloudItem, new_parent_id: str | None, new_name: str | None = None) -> CloudItem:
        self.moved.append((item.item_id, new_parent_id))
        return CloudItem(
            provider=item.provider,
            item_id=item.item_id,
            name=new_name or item.name,
            size_bytes=item.size_bytes,
            mime_type=item.mime_type,
            capture_time=item.capture_time,
            modified_time=item.modified_time,
            gps_lat=item.gps_lat,
            gps_lon=item.gps_lon,
            width=item.width,
            height=item.height,
            content_hashes=dict(item.content_hashes),
            parent_id=new_parent_id,
            album_ids=item.album_ids,
        )

    def create_album(self, name: str) -> str:
        album_id = f"album-{len(self.albums) + 1}"
        self.albums.append(name)
        return album_id

    def revoke(self) -> None:
        self.revoked = True


class FakeCloudProvider(CloudProvider):
    """Test provider backed by FakeTransport. Used by the sandbox tests and
    by the e2e report's cloud section — never a real account."""

    info = ProviderInfo(
        provider_id=ProviderId.GOOGLE_DRIVE,
        display_name="Fake Cloud (test only)",
        api_base="fake://test",
        read_scopes=("fake.read",),
        write_scopes=("fake.write",),
        hash_kind="md5",
        supports_folders=True,
        supports_delta=True,
        supports_albums=True,
        live_note="Test fixture only — no network, no real provider.",
    )

    def __init__(self, items: list[CloudItem] | None = None) -> None:
        self.transport = FakeTransport(items=list(items or []))
        super().__init__(self.transport)
