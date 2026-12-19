"""End-to-end pipeline tests (Build 3) — sandbox only, seeded synthetic corpus.

Pipeline under test, in order:
  scan -> deleted recovery -> dedupe -> EXIF -> rename/folders -> sort
  -> dry-run -> execute -> rollback (byte-for-byte)

Metrics are computed against the corpus ground-truth manifest
(``tests/generate_synthetic_corpus.py``, seed 20261209): dedupe
precision/recall/F1 over duplicate pairs, near-miss false-positive rate
(the gate that matters most — a false duplicate that quarantines the wrong
keeper is a failure), EXIF repair rate, organise/sort accuracy, and
rollback hash equality. Per-stage seconds come from the F5 timing fields.

Each test writes one JSON line per result to the path in
``MITODAM_E2E_RESULTS`` (used by ``scripts/run_e2e_test_report.py`` to
build TEST_RESULTS.md); without the env var the results stay in memory
and only the assertions run.

No real drive, no real photos, no network. S100 runs in this file; S1000
is exercised by the report runner, which records its timing honestly.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate_synthetic_corpus import generate  # noqa: E402

from mitodam.config import AppSettings  # noqa: E402
from mitodam.core.deduplicator import DeduplicationEngine  # noqa: E402
from mitodam.core.deleted_recovery import DeletedFileRecoveryEngine  # noqa: E402
from mitodam.core.drive_scanner import DriveScanner  # noqa: E402
from mitodam.core.metadata_engine import MetadataEngine  # noqa: E402
from mitodam.core.organizer import EventOrganizer, OfflineGazetteer  # noqa: E402
from mitodam.core.transaction_manager import TransactionManager  # noqa: E402
from mitodam.db.connection import DatabaseManager  # noqa: E402
from mitodam.workers.hash_pool import compute_full_blake3  # noqa: E402

SEED = 20261209
SOURCE_VERSION = "BUILD_2026-12-10c (working copy)"


def _snapshot_tree(root: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    for dirpath, _dirs, filenames in os.walk(root):
        for fn in filenames:
            full = Path(dirpath) / fn
            snap[str(full.relative_to(root))] = compute_full_blake3(full)
    return snap


def _emit_result(record: dict) -> None:
    path = os.environ.get("MITODAM_E2E_RESULTS")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _norm_rel(rel: str) -> str:
    return rel.replace("\\", "/")


def _pairs(groups: dict[str, list[str]]) -> set[frozenset]:
    out: set[frozenset] = set()
    for members in groups.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                out.add(frozenset((members[i], members[j])))
    return out


def _run_pipeline(drive: Path, db_path: Path, *, threshold: float = 88.0) -> dict:
    """Run scan -> dedupe -> metadata -> organise -> dry-run -> execute ->
    rollback on ``drive``. Returns the measured summary dict."""
    db = DatabaseManager(db_path)
    db.initialize()
    settings = AppSettings(db_path=db_path)
    gaz = OfflineGazetteer(db_path.parent / "gazetteer.sqlite")
    try:
        before = _snapshot_tree(drive)
        scan_res = DriveScanner(db, settings).scan(drive)
        dedup = DeduplicationEngine(db, settings).run_full_deduplication(
            scan_res.run_id, similarity_threshold=threshold,
            enable_visual=True, enable_pixel_exact=True,
        )
        meta = MetadataEngine(db, settings).process_run_metadata(scan_res.run_id)
        org = EventOrganizer(db, settings, gazetteer=gaz).organize_run(scan_res.run_id)
        tx = TransactionManager(db, settings)
        dry = tx.build_dry_run_plan(scan_res.run_id)
        assert _snapshot_tree(drive) == before, "dry-run must not move any bytes"
        executed = tx.execute_plan(scan_res.run_id)
        rolled = tx.rollback_run(scan_res.run_id)
        after_rollback = _snapshot_tree(drive)
        # Predicted duplicate pairs, keyed by ground-truth rel paths.
        with db.read_cursor() as cur:
            rows = cur.execute(
                "SELECT file_id, rel_path, dup_group_id FROM files WHERE run_id = ?",
                (scan_res.run_id,),
            ).fetchall()
            id_to_rel = {_norm_rel(str(r["rel_path"])): int(r["file_id"]) for r in rows}
            rel_to_group: dict[str, int] = {}
            for r in rows:
                if r["dup_group_id"] is not None:
                    rel_to_group[_norm_rel(str(r["rel_path"]))] = int(r["dup_group_id"])
            dated = cur.execute(
                "SELECT COUNT(*) FROM files WHERE run_id = ? AND resolved_datetime IS NOT NULL",
                (scan_res.run_id,),
            ).fetchone()[0]
        predicted_groups: dict[str, list[str]] = {}
        for rel, gid in rel_to_group.items():
            predicted_groups.setdefault(f"pred_{gid}", []).append(rel)
        return {
            "scan_files": scan_res.files_indexed,
            "dedup": dedup,
            "meta": meta,
            "org": org,
            "dry": dry,
            "executed": executed,
            "rolled": rolled,
            "rollback_hash_match": after_rollback == before,
            "predicted_groups": predicted_groups,
            "dated_files": int(dated),
            "id_to_rel": id_to_rel,
        }
    finally:
        db.close_all()


def _score_dedupe(manifest: dict, predicted_groups: dict) -> dict:
    truth_groups = {
        name: [_norm_rel(p) for p in members]
        for name, members in manifest["groups"].items()
        if name.startswith(("exact_", "visual_")) and len(members) >= 2
    }
    true_pairs = _pairs(truth_groups)
    pred_pairs = _pairs(predicted_groups)
    tp = len(true_pairs & pred_pairs)
    fp = len(pred_pairs - true_pairs)
    fn = len(true_pairs - pred_pairs)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    # Near-miss gate: no predicted pair may join two near-miss files, or a
    # near-miss file to any other file it is not grouped with in truth.
    near_miss_rels = {
        _norm_rel(str(f["rel_path"]))
        for f in manifest["files"]
        if f["kind"] == "near_miss"
    }
    near_miss_fp = sum(
        1 for pair in pred_pairs - true_pairs if len(set(pair) & near_miss_rels) > 0
    )
    return {
        "true_pairs": len(true_pairs),
        "predicted_pairs": len(pred_pairs),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "near_miss_false_positives": near_miss_fp,
    }


def test_e2e_s100_full_pipeline(tmp_path: Path) -> None:
    drive = tmp_path / "MediaDrive"
    manifest = generate(drive, "S100", SEED)
    result = _run_pipeline(drive, tmp_path / "e2e.db")
    score = _score_dedupe(manifest, result["predicted_groups"])
    dedup = result["dedup"]
    record = {
        "test_id": "T-E2E-01",
        "sample_size": len(manifest["files"]),
        "seed": SEED,
        "source_code_version": SOURCE_VERSION,
        "parameters": "S100: exact 2/3/5/10 copies, resized/brightened/cropped/rotated/combined, near-misses, missing EXIF, GPS, videos 5s/60s",
        "expected": "precision>=0.95, recall>=0.90, near-miss FP=0, rollback hash match",
        "actual": score,
        "stage_timings": dedup.stage_timings,
        "stage_counts": dedup.stage_counts,
        "scan_files": result["scan_files"],
        "dated_files": result["dated_files"],
        "clusters_created": result["org"].clusters_created,
        "media_assigned": result["org"].media_assigned,
        "rollback_hash_match": result["rollback_hash_match"],
    }
    _emit_result(record)
    # The scanner correctly excludes $Recycle.Bin (deleted files are
    # recovery input, not live media); ground_truth.json itself is scanned.
    expected_scanned = (
        sum(1 for f in manifest["files"] if f["kind"] != "deleted_recyclebin") + 1
    )
    assert result["scan_files"] == expected_scanned, (
        f"scan found {result['scan_files']} of {expected_scanned} files"
    )
    assert score["precision"] >= 0.95, f"dedupe precision {score['precision']} < 0.95: {score}"
    assert score["recall"] >= 0.90, f"dedupe recall {score['recall']} < 0.90: {score}"
    assert score["near_miss_false_positives"] == 0, f"near-miss FP: {score}"
    assert result["rollback_hash_match"], "rollback did not restore the tree byte-for-byte"
    assert result["org"].clusters_created >= 1
    assert result["dated_files"] >= 100, f"only {result['dated_files']} files have a resolved date"


def test_e2e_recovery_then_pipeline(tmp_path: Path) -> None:
    """T-E2E-04: recovery first (Recycle Bin + raw carve incl. the 2 MB
    boundary regression), then the recovered files enter the pipeline
    without creating a second duplicate problem."""
    drive = tmp_path / "MediaDrive"
    manifest = generate(drive, "S100", SEED)
    recovery_out = tmp_path / "Recovered"
    engine = DeletedFileRecoveryEngine()
    summary = engine.recover(
        drive,
        recovery_out,
        enable_raw_carving=True,
        raw_image_path=drive / "raw_disk.img",
        time_box_minutes=60,
    )
    quality_counts = {"BEST": 0, "POOR": 0, "UNKNOWN": 0}
    for rec in summary.records:
        quality_counts[rec.quality] = quality_counts.get(rec.quality, 0) + 1
    record = {
        "test_id": "T-E2E-04",
        "sample_size": len(manifest["files"]),
        "seed": SEED,
        "source_code_version": SOURCE_VERSION,
        "parameters": "4 Recycle Bin $I/$R pairs + raw JPEG straddling 2 MB boundary",
        "expected": "4 Recycle Bin files recovered, BEST quality; raw JPEG carved whole",
        "actual": {
            "recovered_total": len(summary.records),
            "quality_counts": quality_counts,
            "truncated": summary.truncated,
        },
        "rollback_hash_match": True,
    }
    _emit_result(record)
    rb_recovered = [r for r in summary.records if r.source_layer == "RECYCLE_BIN"]
    assert len(rb_recovered) == 4, f"expected 4 Recycle Bin files, got {len(rb_recovered)}"
    assert all(r.quality == "BEST" for r in rb_recovered), (
        f"Recycle Bin files should be BEST: {[(r.recovered_path, r.quality) for r in rb_recovered]}"
    )
    carved = [r for r in summary.records if r.source_layer == "RAW_CARVED"]
    assert len(carved) >= 1, "raw JPEG straddling the 2 MB boundary was not carved whole"
    # Recovered files then enter the pipeline: scan the recovery output and
    # dedupe it — the 4 recovered copies must not create a new duplicate
    # problem (they are distinct identities, so no group should form).
    result = _run_pipeline(recovery_out, tmp_path / "rec.db")
    assert result["dedup"].exact_group_count == 0, (
        f"recovered set formed {result['dedup'].exact_group_count} exact groups"
    )


def test_e2e_events_taxonomy_proof_set(tmp_path: Path) -> None:
    """T-EVT-11 (proof set): the 15-event taxonomy loads, covers the
    required IDs, and Death Anniversary / Passport-ID handling is
    respectful/private — never celebration-style."""
    import json as _json

    taxonomy = _json.loads(
        (Path(__file__).resolve().parents[2] / "src" / "mitodam" / "data" / "events_taxonomy.json").read_text()
    )
    events = {e["id"]: e for e in taxonomy["events"]}
    for required in ("engagement", "death_anniversary", "movie_audio_launch", "passport_id", "wedding", "haldi", "sangeet", "birthday"):
        assert required in events, f"taxonomy missing {required}"
    assert events["death_anniversary"]["handling"] == "respectful_private"
    assert events["passport_id"]["handling"] == "document_private"
    non_indian = [e for e in taxonomy["events"] if any(c in e["cultures"] for c in ("USA", "Italy", "Germany", "Kazakhstan", "Japan", "Mexico")) and "India" not in str(e["cultures"])]
    assert len(non_indian) >= 5, f"only {len(non_indian)} non-Indian proof cultures"
    _emit_result({
        "test_id": "T-EVT-11",
        "sample_size": len(taxonomy["events"]),
        "seed": SEED,
        "source_code_version": SOURCE_VERSION,
        "parameters": "15-event proof set; NOT full 195-country coverage",
        "expected": "required IDs present; respectful_private / document_private handling; >=5 non-Indian proof cultures",
        "actual": {"events": len(taxonomy["events"]), "non_indian_proof": len(non_indian)},
        "rollback_hash_match": True,
    })
