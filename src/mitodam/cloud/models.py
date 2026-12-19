"""Cloud phase (Build 3) — opt-in, virtual, metadata-first cloud connections.

MitoDAM has **no server**. A cloud connection is a direct, OAuth-authorised
connection from the user's own Windows machine to the provider (Google /
Microsoft). Nothing is uploaded to MitoDAM, and nothing is bulk-downloaded:
the catalogue is metadata first; full files are downloaded only on demand,
to a temp file, and deleted after use.

Honest limits (cloud-test-events-plan.md §1):
- Google Photos: the Picker API is the current user-selection path; full
  library listing is restricted since the 2025 API changes. This connector
  therefore does NOT claim a silent full-library listing — see
  ``GooglePhotosProvider.requires_picker``.
- Google Drive: full-library listing + delta sync + folder moves exist.
- OneDrive: personal + work/school (Entra ID) via Microsoft Graph; a tenant
  may require admin consent — that error is surfaced explicitly, never
  hidden behind a generic failure.
- iCloud / Apple Photos: Apple offers NO public iCloud Photos API for a
  third-party Windows app. The honest routes are the iCloud-for-Windows
  local sync folder (a local source) and the user-initiated transfer of
  iCloud Photos to Google Photos (see ``icloud.py``).

No real network is used by this package: providers talk through an injected
``transport`` object. The default transport raises before any socket is
opened, so the sandbox (and a machine with no network) can never leak a
request. Live transports are a Windows-runtime concern, not part of this
build; the interfaces they must satisfy are defined here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum


class CloudError(Exception):
    """Base error for cloud operations."""


class CloudNotConnectedError(CloudError):
    """No live transport / no OAuth session for this provider."""


class AdminConsentRequiredError(CloudError):
    """The Entra ID tenant requires an admin to approve the app first."""

    def __init__(self, provider: str, scopes: tuple[str, ...]) -> None:
        self.provider = provider
        self.scopes = scopes
        scope_list = "\n".join(f"  - {s}" for s in scopes)
        super().__init__(
            f"{provider}: your organisation requires admin consent before "
            f"MitoDAM can connect. Ask your IT admin to approve these "
            f"permissions (read-only unless you enable moves):\n{scope_list}\n"
            "No tenant admin credentials are ever entered into MitoDAM."
        )


class ProviderId(StrEnum):
    GOOGLE_PHOTOS = "google_photos"
    GOOGLE_DRIVE = "google_drive"
    ONEDRIVE_PERSONAL = "onedrive_personal"
    ONEDRIVE_ORGANISATION = "onedrive_organisation"


@dataclass(frozen=True)
class CloudItem:
    """One metadata record from a provider catalogue — no photo bytes."""

    provider: ProviderId
    item_id: str
    name: str
    size_bytes: int | None = None
    mime_type: str | None = None
    capture_time: datetime | None = None
    modified_time: datetime | None = None
    gps_lat: float | None = None
    gps_lon: float | None = None
    width: int | None = None
    height: int | None = None
    # Provider-supplied content hash, keyed by algorithm name, e.g.
    # {"md5": "..."} (Drive), {"quickXorHash": "..."} (OneDrive).
    # Google Photos exposes no stable content hash — that field stays empty
    # and Tier 1 exact matching is weaker there by design.
    content_hashes: dict[str, str] = field(default_factory=dict)
    parent_id: str | None = None
    album_ids: tuple[str, ...] = ()
    trashed: bool = False


@dataclass
class CloudJournalEntry:
    """Audit-trail entry for one cloud action (local SQLite journal in v1)."""

    provider: ProviderId
    action: str  # connect | sync | move | album_create | disconnect | rollback
    item_id: str
    detail: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    reversible: bool = False
    reverse_detail: str = ""


class DedupeTier(StrEnum):
    """Cross local/cloud dedupe tiers (plan §1.0)."""

    EXACT = "exact"  # Tier 1: size + capture time + same-algorithm hash
    PROBABLE = "probable"  # Tier 2: needs a visual check, never auto-merged
    VISUAL_CANDIDATE = "visual_candidate"  # Tier 3: download to temp, compare
    UNIQUE = "unique"
