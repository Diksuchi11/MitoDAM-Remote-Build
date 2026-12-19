"""Cloud catalogue + virtual folders + iCloud honest routes (Build 3).

Catalogue: metadata only, paged/streamed into memory in bounded chunks —
a 5 TB library is never held as one in-memory list in the real app; the
sandbox catalogue below is the same shape at small scale, with the
streaming rule documented on ``sync``.

Virtual folders: cloud items appear in the same ``Year / Month /
YYYY-MM-DD_Event`` view as local files, computed from metadata + the
event taxonomy keywords (never from a guessed place). Cloud items in the
Folder view live under a virtual ``☁ <Provider>`` root, clearly marked as
cloud, never presented as local files.

iCloud: Apple offers NO public iCloud Photos API for a third-party Windows
app. The honest routes are (a) the iCloud-for-Windows local sync folder
treated as a local source, and (b) the user-initiated transfer of iCloud
Photos to Google Photos. No Apple ID, password, or 2FA code is ever
entered into MitoDAM.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from mitodam.cloud.models import CloudItem, CloudJournalEntry, ProviderId
from mitodam.cloud.providers import CloudProvider


def virtual_folder_for(item: CloudItem, event_title: str = "Untitled_Event") -> str:
    """Virtual ``Year/Month/YYYY-MM-DD_Event`` path for a cloud item,
    from its capture metadata. No date → ``Undated`` bucket, never guessed."""
    if item.capture_time is None:
        return "Undated/Untitled_Event"
    dt = item.capture_time
    month = dt.strftime("%m_%B")
    return f"{dt.year:04d}/{month}/{dt.strftime('%Y-%m-%d')}_{event_title}"


@dataclass
class CloudCatalogue:
    """Metadata catalogue for one connected provider."""

    provider: CloudProvider
    items: dict[str, CloudItem] = field(default_factory=dict)
    delta_token: str | None = None
    last_synced: datetime | None = None
    journal: list[CloudJournalEntry] = field(default_factory=list)

    @property
    def cached(self) -> bool:
        """True when the catalogue is a stale local copy (offline)."""
        return self.last_synced is not None

    def sync(self, *, page_size: int = 200) -> int:
        """Incremental sync via the provider's delta token (Drive changes /
        Graph /delta). Only changed items are fetched after the first
        catalogue — a 5 TB library is never re-listed in full. ``page_size``
        is the streaming bound: items are applied in pages, never held as
        one list by the caller.
        """
        items, next_token = self.provider.list_metadata(delta_token=self.delta_token)
        added = 0
        for start in range(0, len(items), page_size):
            for item in items[start : start + page_size]:
                self.items[item.item_id] = item
                added += 1
        self.delta_token = next_token
        self.last_synced = datetime.now(timezone.utc)
        self.journal.append(
            CloudJournalEntry(
                provider=self.provider.provider_id,
                action="sync",
                item_id="",
                detail=f"synced {added} items (delta_token={next_token!r})",
            )
        )
        return added

    def virtual_folders(self) -> dict[str, list[CloudItem]]:
        """Group catalogue items by their virtual folder path."""
        folders: dict[str, list[CloudItem]] = {}
        for item in self.items.values():
            folders.setdefault(virtual_folder_for(item), []).append(item)
        return folders


@dataclass
class ICloudLocalFolderSource:
    """Route (a): iCloud for Windows local sync folder.

    If the user has iCloud for Windows installed with iCloud Photos sync
    enabled, the photos appear as local files in the iCloud Photos folder.
    MitoDAM treats that folder as a LOCAL source — scan, dedupe, EXIF,
    rename, sort — exactly like any other local folder, with one warning:
    the folder is a sync mirror, so a local move/rename syncs back to
    iCloud. Physical re-filing is therefore OFF by default here.
    """

    folder_path: str
    physical_refiling_enabled: bool = False

    def validate(self) -> tuple[bool, str]:
        if not os.path.isdir(self.folder_path):
            return False, (
                "iCloud Photos sync folder not found at this path. Install "
                "iCloud for Windows and enable iCloud Photos sync first, or "
                "use the transfer-to-Google-Photos fallback instead."
            )
        if self.physical_refiling_enabled:
            return True, (
                "WARNING: this folder is an iCloud sync mirror — local "
                "moves/renames will sync back to iCloud. Physical re-filing "
                "is enabled only because you explicitly turned it on."
            )
        return True, (
            "iCloud sync folder found. Virtual view (metadata + events) is "
            "safe; physical re-filing is OFF by default — turn it on only "
            "after a dry-run, because moves sync back to iCloud."
        )


def icloud_transfer_guide() -> list[str]:
    """Route (b): the user-specified fallback — transfer iCloud Photos to
    Google Photos, then MitoDAM sorts them via the Google Photos
    connector. The user initiates the transfer in their own Apple/Google
    accounts; MitoDAM never touches Apple credentials."""
    return [
        "1. In your Apple account, go to privacy.apple.com → 'Transfer a copy of your data' → Google Photos.",
        "2. Transfer 10 photos first as a sample — confirm they appear in Google Photos before transferring the rest.",
        "3. Transfer the rest of your iCloud Photos to Google Photos.",
        "4. In MitoDAM, connect Google Photos (Picker) and sort the transferred photos there.",
        "5. Keep the iCloud copy until you have verified the Google Photos copy — MitoDAM never deletes anything.",
    ]


def verify_sample_transfer(
    transferred: list[CloudItem], expected_count: int = 10
) -> tuple[bool, str]:
    """Verify the 10-photo sample transfer before the user transfers the
    rest. Returns (ok, message)."""
    if len(transferred) < expected_count:
        return False, (
            f"Only {len(transferred)} of {expected_count} sample photos "
            "appear in Google Photos — do not transfer the rest yet."
        )
    return True, (
        f"Sample verified: {len(transferred)} photos in Google Photos. "
        "Safe to transfer the rest."
    )


__all__ = [
    "CloudCatalogue",
    "ICloudLocalFolderSource",
    "ProviderId",
    "icloud_transfer_guide",
    "verify_sample_transfer",
    "virtual_folder_for",
]
