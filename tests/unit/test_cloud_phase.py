"""Cloud phase tests (Build 3) — sandbox only, fake providers, no network,
no real accounts, no real tokens.

Covers: token stores (in-memory round-trip; Windows store unavailable on
Linux), provider honesty (Google Photos refuses a silent full-library
listing; OneDrive admin-consent error), tiered dedupe (exact / probable /
visual-candidate / unique, MD5 never equated with blake3), catalogue sync
+ delta + virtual folders, manager connect / dry-run (read-only default) /
apply / rollback / disconnect, iCloud local folder + transfer fallback.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mitodam.cloud import (
    AdminConsentRequiredError,
    CloudCatalogue,
    CloudError,
    CloudManager,
    FakeCloudProvider,
    GoogleDriveProvider,
    GooglePhotosProvider,
    ICloudLocalFolderSource,
    InMemoryTokenStore,
    LocalFileRef,
    NoLiveTransport,
    OneDriveProvider,
    WindowsCredentialManagerTokenStore,
    classify_cloud_item,
    icloud_transfer_guide,
    md5_of_bytes,
    verify_sample_transfer,
    virtual_folder_for,
)
from mitodam.cloud.models import CloudItem, DedupeTier, ProviderId


def _item(item_id: str, name: str, size: int, dt: datetime, hashes: dict | None = None) -> CloudItem:
    return CloudItem(
        provider=ProviderId.GOOGLE_DRIVE,
        item_id=item_id,
        name=name,
        size_bytes=size,
        mime_type="image/jpeg",
        capture_time=dt,
        content_hashes=dict(hashes or {}),
    )


DT = datetime(2024, 7, 14, 10, 15, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Token stores
# ---------------------------------------------------------------------------


def test_in_memory_token_store_roundtrip_and_delete() -> None:
    store = InMemoryTokenStore()
    store.put("google_drive", "user@example.com", "access-1", "refresh-1")
    assert store.get("google_drive", "user@example.com") == ("access-1", "refresh-1")
    store.delete("google_drive", "user@example.com")
    assert store.get("google_drive", "user@example.com") is None


def test_windows_token_store_unavailable_on_linux() -> None:
    if sys.platform == "win32":
        pytest.skip("Windows-only test path")
    store = WindowsCredentialManagerTokenStore()
    with pytest.raises(CloudError):
        store.put("google_drive", "user@example.com", "a", "r")


# ---------------------------------------------------------------------------
# Provider honesty — no silent listing, no hidden network
# ---------------------------------------------------------------------------


def test_no_live_transport_raises_before_network() -> None:
    provider = GoogleDriveProvider()  # default transport: NoLiveTransport
    with pytest.raises(CloudError):
        provider.list_metadata()


def test_google_photos_refuses_silent_full_library_listing() -> None:
    provider = GooglePhotosProvider()
    assert provider.requires_picker is True
    with pytest.raises(CloudError, match="Picker"):
        provider.list_metadata()
    picked = [_item("p1", "IMG_001.jpg", 100, DT)]
    assert provider.list_picked_metadata(picked) == picked


def test_onedrive_admin_consent_error_names_scopes() -> None:
    provider = OneDriveProvider(organisation=True, tenant_id="tenant-1")
    assert provider.provider_id == ProviderId.ONEDRIVE_ORGANISATION
    with pytest.raises(AdminConsentRequiredError) as excinfo:
        provider.raise_admin_consent_required()
    assert "Files.Read" in str(excinfo.value)
    assert "admin consent" in str(excinfo.value).lower()


def test_onedrive_personal_vs_organisation_are_separate() -> None:
    personal = OneDriveProvider(organisation=False)
    org = OneDriveProvider(organisation=True)
    assert personal.provider_id != org.provider_id


# ---------------------------------------------------------------------------
# Tiered dedupe
# ---------------------------------------------------------------------------


def test_tier1_exact_needs_like_for_like_hash() -> None:
    data = b"photo-bytes"
    cloud = _item("c1", "IMG_001.jpg", len(data), DT, {"md5": md5_of_bytes(data)})
    local = LocalFileRef(
        file_id=7, size_bytes=len(data), capture_time_iso="2024-07-14T10:15:00Z",
        filename_stem="IMG_001", hashes={"md5": md5_of_bytes(data), "blake3": "abc"},
    )
    tier, fid, _ = classify_cloud_item(cloud, [local], provider_hash_kind="md5")
    assert tier == DedupeTier.EXACT and fid == 7


def test_md5_is_never_equated_with_blake3() -> None:
    # Same digest string, wrong algorithm name: must NOT be Tier 1 exact.
    cloud = _item("c1", "IMG_001.jpg", 11, DT, {"md5": "deadbeef"})
    local = LocalFileRef(
        file_id=7, size_bytes=11, capture_time_iso="2024-07-14T10:15:00Z",
        filename_stem="IMG_001", hashes={"blake3": "deadbeef"},
    )
    tier, _, _ = classify_cloud_item(cloud, [local], provider_hash_kind="md5")
    assert tier != DedupeTier.EXACT


def test_tier2_probable_never_auto_merged_and_tier3_candidate() -> None:
    cloud = _item("c2", "IMG_002.jpg", 50, DT)
    local = LocalFileRef(
        file_id=8, size_bytes=50, capture_time_iso="2024-07-14T10:15:00Z",
        filename_stem="IMG_002", hashes={},
    )
    tier, fid, reason = classify_cloud_item(cloud, [local], provider_hash_kind="md5")
    assert tier == DedupeTier.PROBABLE and fid == 8
    assert "never auto-merged" in reason

    cloud3 = _item("c3", "other.jpg", 50, datetime(2025, 1, 1, tzinfo=timezone.utc))
    tier3, _, _ = classify_cloud_item(cloud3, [local], provider_hash_kind="md5")
    assert tier3 == DedupeTier.VISUAL_CANDIDATE

    cloud4 = _item("c4", "new.jpg", 999, datetime(2025, 1, 1, tzinfo=timezone.utc))
    tier4, _, _ = classify_cloud_item(cloud4, [local], provider_hash_kind="md5")
    assert tier4 == DedupeTier.UNIQUE


# ---------------------------------------------------------------------------
# Catalogue sync + virtual folders
# ---------------------------------------------------------------------------


def test_catalogue_sync_delta_and_virtual_folders() -> None:
    provider = FakeCloudProvider([_item("a", "IMG_001.jpg", 10, DT), _item("b", "IMG_002.jpg", 20, DT)])
    catalogue = CloudCatalogue(provider=provider)
    assert catalogue.sync() == 2
    assert catalogue.last_synced is not None
    # Second sync with the same delta token fetches nothing new.
    assert catalogue.sync() == 0
    # Adding items after the first sync: delta returns only the new ones.
    provider.transport.items.append(_item("c", "IMG_003.jpg", 30, DT))
    assert catalogue.sync() == 1
    folders = catalogue.virtual_folders()
    assert "2024/07_July/2024-07-14_Untitled_Event" in folders
    assert len(folders["2024/07_July/2024-07-14_Untitled_Event"]) == 3


def test_virtual_folder_undated_never_guessed() -> None:
    item = CloudItem(provider=ProviderId.GOOGLE_DRIVE, item_id="x", name="no-date.jpg")
    assert virtual_folder_for(item).startswith("Undated/")


# ---------------------------------------------------------------------------
# Manager: connect / dry-run / apply / rollback / disconnect
# ---------------------------------------------------------------------------


def test_manager_connect_sync_dryrun_apply_rollback_disconnect() -> None:
    provider = FakeCloudProvider([_item("a", "IMG_001.jpg", 10, DT)])
    manager = CloudManager()
    manager.connect(provider, account="user@example.com", access_token="at", refresh_token="rt")
    assert manager.token_store.get("google_drive", "user@example.com") == ("at", "rt")
    assert manager.sync(ProviderId.GOOGLE_DRIVE) == 1

    # Read-only by default: dry-run with no write consent plans nothing.
    assert manager.dry_run_plan(ProviderId.GOOGLE_DRIVE, allow_writes=False) == []
    plans = manager.dry_run_plan(ProviderId.GOOGLE_DRIVE, allow_writes=True)
    assert len(plans) == 1 and plans[0].action == "move"
    assert manager.apply_plan(ProviderId.GOOGLE_DRIVE, plans) == 1
    assert provider.transport.moved == [("a", "folder:2024/07_July/2024-07-14_Untitled_Event")]
    assert manager.rollback(ProviderId.GOOGLE_DRIVE) == 1
    assert provider.transport.moved[-1] == ("a", None)

    manager.disconnect(ProviderId.GOOGLE_DRIVE, account="user@example.com")
    assert manager.token_store.get("google_drive", "user@example.com") is None
    assert provider.transport.revoked is True


def test_manager_disconnect_deletes_token_even_if_revoke_fails() -> None:
    provider = FakeCloudProvider([])
    manager = CloudManager()
    manager.connect(provider, account="u", access_token="at", refresh_token="rt")
    # Break revoke: manager must still delete the local token.
    provider.transport.revoke = lambda: (_ for _ in ()).throw(RuntimeError("revoke down"))  # type: ignore[method-assign]
    manager.disconnect(ProviderId.GOOGLE_DRIVE, account="u")
    assert manager.token_store.get("google_drive", "u") is None


# ---------------------------------------------------------------------------
# iCloud honest routes
# ---------------------------------------------------------------------------


def test_icloud_local_folder_source(tmp_path: Path) -> None:
    missing = ICloudLocalFolderSource(folder_path=str(tmp_path / "NoSuchFolder"))
    ok, msg = missing.validate()
    assert ok is False and "iCloud for Windows" in msg

    folder = tmp_path / "iCloud Photos"
    folder.mkdir()
    source = ICloudLocalFolderSource(folder_path=str(folder))
    ok, msg = source.validate()
    assert ok is True and "OFF by default" in msg


def test_icloud_transfer_guide_and_sample_verification() -> None:
    steps = icloud_transfer_guide()
    assert len(steps) >= 4
    assert any("10 photos first" in s for s in steps)
    assert any("privacy.apple.com" in s for s in steps)

    ok, _ = verify_sample_transfer([_item(f"s{i}", f"IMG_{i}.jpg", 10, DT) for i in range(10)])
    assert ok is True
    ok2, msg2 = verify_sample_transfer([_item("s0", "IMG_0.jpg", 10, DT)])
    assert ok2 is False and "do not transfer the rest yet" in msg2
