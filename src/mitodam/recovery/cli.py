"""Command-line interface for MitoDAM's clean-room open-standards file-recovery engine.

Usage:
    python -m mitodam.recovery triage C:\\ --json
    python -m mitodam.recovery image C:\\re-lab\\disk.img D:\\images\\copy.img
    python -m mitodam.recovery scan D:\\images\\copy.img --mode combined --preview --extract D:\\recovered
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Sequence

from mitodam.config import default_app_data_dir

from .engine import FileRecoveryEngine
from .models import ScanMode
from .storage import assess_target_safety, capture_readonly_image


def _configure_cli_logging(log_file: str | None = None, *, verbose: bool = False) -> None:
    root = logging.getLogger("mitodam.recovery")
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    if not root.handlers:
        try:
            target_log = Path(log_file) if log_file else (default_app_data_dir() / "logs" / "mitodam.log")
            target_log.parent.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(target_log, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
            root.addHandler(fh)
        except OSError:
            pass


def _serialize(obj):
    if dataclasses.is_dataclass(obj):
        return {
            f.name: _serialize(getattr(obj, f.name))
            for f in dataclasses.fields(obj)
            if f.name not in ("resident_data", "thumbnail_png_bytes")
        }
    if isinstance(obj, bytes):
        return f"<bytes:{len(obj)}>"
    if isinstance(obj, (list, tuple)):
        return [_serialize(x) for x in obj]
    if isinstance(obj, dict):
        return {
            str(k): _serialize(v)
            for k, v in obj.items()
            if k not in ("resident_data", "thumbnail_png_bytes")
        }
    return obj


def _parse_mode(raw: str) -> ScanMode:
    mapping = {
        "quick": ScanMode.QUICK_METADATA,
        "quick_metadata": ScanMode.QUICK_METADATA,
        "deep": ScanMode.DEEP_CARVE,
        "deep_carve": ScanMode.DEEP_CARVE,
        "combined": ScanMode.COMBINED,
    }
    key = raw.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unknown scan mode {raw!r}; expected quick, deep, or combined.")
    return mapping[key]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mitodam-recover",
        description="MitoDAM clean-room open-standards read-only file-recovery CLI.",
    )
    parser.add_argument("--log-file", default=None, help="Optional log file path (defaults to MitoDAM app log).")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_triage = sub.add_parser("triage", help="Inspect drive/image hardware, SSD/TRIM risk, and recommended plan.")
    p_triage.add_argument("target", help="Disk image path (.img/.dd) or Windows drive root (e.g. C:\\).")
    p_triage.add_argument("--json", dest="as_json", action="store_true", help="Emit machine-readable JSON.")

    p_img = sub.add_parser("image", help="Capture a strictly read-only sector image to separate storage.")
    p_img.add_argument("source", help="Source disk image or volume path.")
    p_img.add_argument("dest", help="Destination .img file path (must be on separate storage/folder).")
    p_img.add_argument("--max-mb", type=int, default=None, help="Optional cap in MiB.")
    p_img.add_argument("--json", dest="as_json", action="store_true", help="Emit machine-readable JSON.")

    p_scan = sub.add_parser("scan", help="Scan a disk image or read-only volume for deleted files.")
    p_scan.add_argument("target", help="Disk image path (.img/.dd) or read-only volume path.")
    p_scan.add_argument("--mode", default="combined", choices=["quick", "deep", "combined"], help="Scan strategy.")
    p_scan.add_argument("--include-active", action="store_true", help="Also list active (non-deleted) metadata entries.")
    p_scan.add_argument("--max-mb", type=int, default=None, help="Optional raw scan byte cap in MiB.")
    p_scan.add_argument("--preview", action="store_true", help="Attach in-memory read-only previews for top candidates.")
    p_scan.add_argument("--extract", default=None, help="Optional isolated output directory for extracted copies.")
    p_scan.add_argument("--include-trimmed", action="store_true", help="Also extract zero-filled/TRIMmed candidates.")
    p_scan.add_argument("--json", dest="as_json", action="store_true", help="Emit machine-readable JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_cli_logging(args.log_file, verbose=args.verbose)

    if args.command == "triage":
        profile = assess_target_safety(args.target)
        recommended_steps = [
            "1. Keep target read-only; stop unnecessary writes immediately."
            + (" Target is the active OS volume — minimize activity and connect external storage." if profile.is_system_volume else ""),
            "2. Capture a read-only sector image (`mitodam-recover image`) to a separate drive before deep scanning.",
            "3. Scan the static image with `--mode combined` to reconcile filesystem metadata with raw header signatures.",
            "4. Extract recovered files strictly to separate media and verify SHA-256 hashes.",
        ]
        payload = {"profile": _serialize(profile), "recommended_plan": recommended_steps}
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Target: {profile.path} ({profile.filesystem.value}, media={profile.media_type}, trim={profile.trim_enabled}, system_volume={profile.is_system_volume})")
            for w in profile.warnings:
                print(f"  [{w.severity.value}] {w.code}: {w.message}")
            print("Recommended Read-Only Plan:")
            for step in recommended_steps:
                print(f"  {step}")
        return 0

    if args.command == "image":
        max_b = args.max_mb * 1024 * 1024 if args.max_mb is not None else None
        audit = capture_readonly_image(args.source, args.dest, max_bytes=max_b)
        if args.as_json:
            print(json.dumps(_serialize(audit), indent=2))
        else:
            print(f"Captured {audit.bytes_captured:,} bytes -> {audit.dest_image_path}")
            print(f"SHA-256: {audit.sha256} (zero sectors: {audit.zero_sectors:,}, read errors: {len(audit.read_error_offsets)})")
        return 0

    if args.command == "scan":
        engine = FileRecoveryEngine()
        mode = _parse_mode(args.mode)
        max_b = args.max_mb * 1024 * 1024 if args.max_mb is not None else None
        report = engine.scan(
            args.target,
            mode=mode,
            include_active=args.include_active,
            max_raw_scan_bytes=max_b,
        )
        previews = []
        if args.preview:
            for cand in report.candidates[:25]:
                previews.append(_serialize(engine.preview_candidate(args.target, cand)))
        extracted = []
        if args.extract:
            audits = engine.extract_all(
                args.target,
                report.candidates,
                args.extract,
                include_trimmed=args.include_trimmed,
            )
            extracted = [_serialize(a) for a in audits]

        if args.as_json:
            print(
                json.dumps(
                    {
                        "report": _serialize(report),
                        "previews": previews,
                        "extracted": extracted,
                    },
                    indent=2,
                )
            )
        else:
            print(
                f"Scan ({mode.value}) on {report.target_profile.path} [{report.target_profile.filesystem.value}]: "
                f"{len(report.candidates)} candidate(s) in {report.elapsed_seconds:.3f}s"
            )
            for w in report.warnings:
                print(f"  [{w.severity.value}] {w.code}: {w.message}")
            for cand in report.candidates:
                flags_str = ",".join(f.value for f in cand.health_flags)
                print(
                    f"  - {cand.filename} ({cand.size_bytes:,} B, {cand.source.value}, "
                    f"conf={cand.confidence:.2f}, flags=[{flags_str}])"
                )
            if extracted:
                print(f"Extracted {len(extracted)} file(s) safely to {args.extract}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
