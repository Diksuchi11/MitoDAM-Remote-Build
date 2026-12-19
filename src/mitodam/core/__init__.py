"""Core 5-module full-drive DAM pipeline for MitoDAM.

Exports are LAZY (PEP 562): importing ``mitodam.core.<anything>`` used
to execute this package init, which eagerly imported the deduplicator,
scanner, metadata engine, organizer and transaction manager — and with
them numpy/cv2/PIL — before the first UI frame. Under x64-on-ARM Prism
emulation that is a large slice of the "very heavy / slow to open"
startup the user reported (14 Dec 2026). Names resolve on first use.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY: dict[str, str] = {
    "DeduplicationEngine": ".deduplicator",
    "DedupProgress": ".deduplicator",
    "DedupSummary": ".deduplicator",
    "DriveScanner": ".drive_scanner",
    "ScanProgress": ".drive_scanner",
    "ScanResult": ".drive_scanner",
    "MetadataEngine": ".metadata_engine",
    "MetadataSummary": ".metadata_engine",
    "format_standardized_filename": ".metadata_engine",
    "ClusterSummary": ".organizer",
    "EventNamerProtocol": ".organizer",
    "EventOrganizer": ".organizer",
    "GeminiEventNamer": ".organizer",
    "OfflineGazetteer": ".organizer",
    "OfflineRuleEventNamer": ".organizer",
    "OrganizerSummary": ".organizer",
    "DryRunSummary": ".transaction_manager",
    "ExecutionSummary": ".transaction_manager",
    "RollbackSummary": ".transaction_manager",
    "TransactionManager": ".transaction_manager",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    mod_name = _LAZY.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(mod_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
