"""MitoDAM cloud phase — opt-in, virtual, metadata-first (Build 3).

See ``models.py`` for the honest-limits note. Nothing in this package
opens a socket: providers use an injected transport, and the default
transport raises before any network access.
"""

from mitodam.cloud.catalogue import (
    CloudCatalogue,
    ICloudLocalFolderSource,
    icloud_transfer_guide,
    verify_sample_transfer,
    virtual_folder_for,
)
from mitodam.cloud.dedupe import LocalFileRef, classify_cloud_item, md5_of_bytes
from mitodam.cloud.manager import CloudManager, CloudMovePlan
from mitodam.cloud.models import (
    AdminConsentRequiredError,
    CloudError,
    CloudItem,
    CloudJournalEntry,
    CloudNotConnectedError,
    DedupeTier,
    ProviderId,
)
from mitodam.cloud.providers import (
    CloudProvider,
    FakeCloudProvider,
    GoogleDriveProvider,
    GooglePhotosProvider,
    NoLiveTransport,
    OneDriveProvider,
)
from mitodam.cloud.token_store import (
    InMemoryTokenStore,
    WindowsCredentialManagerTokenStore,
)

__all__ = [
    "AdminConsentRequiredError",
    "CloudCatalogue",
    "CloudError",
    "CloudItem",
    "CloudJournalEntry",
    "CloudManager",
    "CloudMovePlan",
    "CloudNotConnectedError",
    "CloudProvider",
    "DedupeTier",
    "FakeCloudProvider",
    "GoogleDriveProvider",
    "GooglePhotosProvider",
    "ICloudLocalFolderSource",
    "InMemoryTokenStore",
    "LocalFileRef",
    "NoLiveTransport",
    "OneDriveProvider",
    "ProviderId",
    "WindowsCredentialManagerTokenStore",
    "classify_cloud_item",
    "icloud_transfer_guide",
    "md5_of_bytes",
    "verify_sample_transfer",
    "virtual_folder_for",
]
