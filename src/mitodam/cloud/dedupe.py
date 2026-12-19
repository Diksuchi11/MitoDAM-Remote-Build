"""Cross local/cloud dedupe tiers (plan §1.0).

Accuracy rule: a cloud item is NEVER declared a visual duplicate on
metadata alone. Tier 1 is exact only when the provider hash algorithm
matches like-for-like (Drive md5 vs a locally computed md5; OneDrive
quickXorHash vs a locally computed quickXorHash) AND size AND capture
time agree. MD5 is never equated with blake3 — they are different
digests. Google Photos exposes no content hash, so Tier 1 there is
metadata-based and Tier 2/3 carries the accuracy.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from mitodam.cloud.models import CloudItem, DedupeTier


@dataclass(frozen=True)
class LocalFileRef:
    """The local-catalogue fields a cloud comparison needs."""

    file_id: int
    size_bytes: int | None
    capture_time_iso: str | None  # "YYYY-MM-DDTHH:MM:SSZ" or None
    filename_stem: str
    # Locally computed hashes by algorithm name, e.g. {"md5": ...}.
    hashes: dict[str, str]


def _same_capture_time(cloud: CloudItem, local: LocalFileRef) -> bool:
    if cloud.capture_time is None or local.capture_time_iso is None:
        return False
    cloud_iso = cloud.capture_time.strftime("%Y-%m-%dT%H:%M:%SZ")
    return cloud_iso == local.capture_time_iso


def _hash_matches(cloud: CloudItem, local: LocalFileRef) -> bool:
    """Like-for-like provider-hash comparison only."""
    for algo, value in cloud.content_hashes.items():
        if local.hashes.get(algo) == value:
            return True
    return False


def classify_cloud_item(
    cloud: CloudItem,
    local_files: list[LocalFileRef],
    *,
    provider_hash_kind: str,
) -> tuple[DedupeTier, int | None, str]:
    """Classify one cloud item against the local catalogue.

    Returns (tier, matching local file_id or None, reason).
    """
    for local in local_files:
        same_size = (
            cloud.size_bytes is not None
            and local.size_bytes is not None
            and cloud.size_bytes == local.size_bytes
        )
        same_time = _same_capture_time(cloud, local)
        hash_ok = _hash_matches(cloud, local)
        if same_size and same_time and hash_ok:
            return (
                DedupeTier.EXACT,
                local.file_id,
                f"Tier 1 exact: size + capture time + {provider_hash_kind} agree",
            )
    for local in local_files:
        same_size = (
            cloud.size_bytes is not None
            and local.size_bytes is not None
            and cloud.size_bytes == local.size_bytes
        )
        same_time = _same_capture_time(cloud, local)
        same_stem = cloud.name.rsplit(".", 1)[0].lower() == local.filename_stem.lower()
        if same_size and same_time and same_stem:
            return (
                DedupeTier.PROBABLE,
                local.file_id,
                "Tier 2 probable: size + capture time + filename stem agree; "
                "needs a visual check, never auto-merged",
            )
    # Tier 3: only a candidate for a visual check (download to temp).
    for local in local_files:
        same_size = (
            cloud.size_bytes is not None
            and local.size_bytes is not None
            and cloud.size_bytes == local.size_bytes
        )
        if same_size:
            return (
                DedupeTier.VISUAL_CANDIDATE,
                local.file_id,
                "Tier 3 candidate: same size only — download to temp and "
                "compare pHash/dHash locally before any decision",
            )
    return DedupeTier.UNIQUE, None, "No local match on size/time/hash"


def md5_of_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()
