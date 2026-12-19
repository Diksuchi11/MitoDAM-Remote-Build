"""Glass-Styled Pre-Scan Setup & Results Dialogs for Optional Deleted File Recovery."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from mitodam.core.deleted_recovery import (
    HONEST_RECOVERY_LIMITATIONS,
    RecoverySummary,
    probe_raw_volume_read_access,
)
from mitodam.ui.theme.tokens import ThemeMode, build_qss, format_bytes, make_ui_font, parse_theme_mode
from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel, LiquidGlassPill


def _default_recovery_output_dir(source_target: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"MitoDAM_Recovered_{stamp}"
    home_dir = Path.home() / "MitoDAM_Recovered" / base_name
    return str(home_dir)


class RecoverDeletedSetupDialog(QDialog):
    """Pre-scan confirmation & output folder dialog for safe, read-only deleted file recovery."""

    def __init__(
        self,
        source_target: str,
        *,
        mode: ThemeMode = ThemeMode.LIQUID,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._mode = parse_theme_mode(mode)
        self._source_target = os.path.normpath(source_target)
        self.setWindowTitle("Recover Deleted Files (Optional Pre-Scan)")
        self.setMinimumWidth(620)
        self.setStyleSheet(build_qss(self._mode))

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        hdr = QLabel("Recover Deleted Files — Safe Read-Only Pre-Scan")
        hdr.setObjectName("DisplayTitle")
        root.addWidget(hdr)

        sub = QLabel(
            "Scans Recycle Bin ($Recycle.Bin), orphaned .chk / .Trash fragments, and optionally raw unallocated signatures "
            "into a dedicated output folder without modifying source sectors in-place."
        )
        sub.setObjectName("MutedLabel")
        sub.setWordWrap(True)
        root.addWidget(sub)

        # Source & Output Card
        card = LiquidGlassPanel(mode=self._mode, radius=18.0, elevation=1)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(10)

        lbl_src = QLabel(f"Read-Only Source Target:  {self._source_target}")
        lbl_src.setStyleSheet("font-size: 12.5px; font-weight: 700;")
        lbl_src.setWordWrap(True)
        cl.addWidget(lbl_src)

        out_lbl = QLabel("Dedicated Recovery Output Folder (never writes inside source):")
        out_lbl.setStyleSheet("font-size: 11.5px; font-weight: 600;")
        cl.addWidget(out_lbl)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        self.txt_output = QLineEdit(_default_recovery_output_dir(self._source_target))
        self.txt_output.setMinimumHeight(34)
        self.txt_output.textChanged.connect(self._update_same_drive_warning)
        btn_browse = LiquidGlassPill("Browse…", variant="glass", mode=self._mode, min_height=34)
        btn_browse.clicked.connect(self._pick_output_dir)
        out_row.addWidget(self.txt_output, 1)
        out_row.addWidget(btn_browse)
        cl.addLayout(out_row)

        self._lbl_same_drive_warn = QLabel("")
        self._lbl_same_drive_warn.setStyleSheet("color: #F59E0B; font-size: 11px; font-weight: 600;")
        self._lbl_same_drive_warn.setWordWrap(True)
        self._lbl_same_drive_warn.setVisible(False)
        cl.addWidget(self._lbl_same_drive_warn)

        # Opt-in Deep Raw Carving row
        raw_ok, raw_msg = probe_raw_volume_read_access(self._source_target)
        raw_row = QHBoxLayout()
        raw_row.setSpacing(10)
        self.chk_raw_carving = QCheckBox("Also run read-only Deep Raw Signature Carving (JPEG / PNG / PDF)")
        self.chk_raw_carving.setChecked(False)
        self.chk_raw_carving.setEnabled(raw_ok)
        # RU (Build 2): the old 32–2048 MB cap is gone — deep carving is
        # time-boxed instead (Full / 30 / 60 / 120 min, default 60).
        # Cancel anytime writes a resume checkpoint; a time-box expiry
        # pauses with truncated=True and keeps partial results.
        self.combo_time_box = QComboBox()
        self.combo_time_box.addItem("Full drive (no time limit)", None)
        self.combo_time_box.addItem("30 minutes", 30)
        self.combo_time_box.addItem("60 minutes", 60)
        self.combo_time_box.addItem("2 hours", 120)
        self.combo_time_box.setCurrentIndex(2)  # 60 minutes default
        self.combo_time_box.setEnabled(raw_ok)
        raw_row.addWidget(self.chk_raw_carving, 1)
        raw_row.addWidget(self.combo_time_box)
        cl.addLayout(raw_row)

        lbl_raw_note = QLabel(raw_msg)
        lbl_raw_note.setObjectName("MutedLabel")
        lbl_raw_note.setWordWrap(True)
        cl.addWidget(lbl_raw_note)
        root.addWidget(card)

        # Honest Limits Card
        lim_card = LiquidGlassPanel(mode=self._mode, radius=16.0, elevation=1)
        ll = QVBoxLayout(lim_card)
        ll.setContentsMargins(14, 10, 14, 10)
        ll.setSpacing(4)
        lim_hdr = QLabel("Honest Physical Recovery Limits")
        lim_hdr.setStyleSheet("font-size: 11.5px; font-weight: 700; color: #F59E0B;")
        ll.addWidget(lim_hdr)
        for note in HONEST_RECOVERY_LIMITATIONS:
            lbl = QLabel(f"•  {note}")
            lbl.setObjectName("MutedLabel")
            lbl.setWordWrap(True)
            ll.addWidget(lbl)
        root.addWidget(lim_card)

        # Actions
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_cancel = LiquidGlassPill("Cancel", variant="subtle", mode=self._mode, min_height=36)
        btn_cancel.clicked.connect(self.reject)
        self.btn_start = LiquidGlassPill("↺  Start Safe Recovery", variant="primary", mode=self._mode, min_height=36)
        self.btn_start.clicked.connect(self.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(self.btn_start)
        root.addLayout(btn_row)

        self._update_same_drive_warning(self.txt_output.text())

    def _pick_output_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Choose Dedicated Recovery Output Folder",
            os.path.dirname(self.txt_output.text()) or str(Path.home()),
            QFileDialog.Option.ShowDirsOnly,
        )
        if chosen:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.txt_output.setText(os.path.join(chosen, f"MitoDAM_Recovered_{stamp}"))

    def _update_same_drive_warning(self, text: str) -> None:
        src_drv = os.path.splitdrive(os.path.abspath(self._source_target))[0].upper()
        out_drv = os.path.splitdrive(os.path.abspath(text.strip() or "."))[0].upper()
        if src_drv and out_drv and src_drv == out_drv:
            self._lbl_same_drive_warn.setText(
                f"⚠ Notice: Output is on the same drive ({out_drv}\\). For best recovery safety, pick a different drive if available."
            )
            self._lbl_same_drive_warn.setVisible(True)
        else:
            self._lbl_same_drive_warn.setVisible(False)

    @property
    def selected_output_dir(self) -> str:
        return self.txt_output.text().strip()

    @property
    def enable_raw_carving(self) -> bool:
        return bool(self.chk_raw_carving.isChecked())

    @property
    def time_box_minutes(self) -> float | None:
        """Selected deep-carve time-box in minutes, or None for a full drive."""
        val = self.combo_time_box.currentData()
        return None if val is None else float(val)

    @property
    def raw_scan_limit_mb(self) -> int:
        # Legacy property kept for callers that still pass an MB cap;
        # the time-box (see time_box_minutes) supersedes it.
        return 128


class RecoverDeletedSummaryDialog(QDialog):
    """Post-recovery summary modal with optional 1-click handoff to Scan & Find Duplicates."""

    def __init__(
        self,
        summary: RecoverySummary,
        *,
        mode: ThemeMode = ThemeMode.LIQUID,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._mode = parse_theme_mode(mode)
        self._summary = summary
        self.scan_and_dedupe_requested: bool = False

        self.setWindowTitle("Deleted File Recovery Summary")
        self.setMinimumWidth(580)
        self.setStyleSheet(build_qss(self._mode))

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        title_txt = (
            "Recovery Cancelled — Partial Results Saved"
            if summary.cancelled
            else (
                f"Recovered {summary.total_recovered_files:,} Files Safely"
                if summary.total_recovered_files > 0
                else "No Recoverable Deleted Files Found"
            )
        )
        hdr = QLabel(title_txt)
        hdr.setObjectName("DisplayTitle")
        root.addWidget(hdr)

        card = LiquidGlassPanel(mode=self._mode, radius=18.0, elevation=1)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(6)

        stats = QLabel(
            f"Recovered Total:  {summary.total_recovered_files:,} files  ({format_bytes(summary.total_recovered_bytes)})  "
            f"in {summary.elapsed_seconds:.2f}s"
        )
        stats.setFont(make_ui_font(10.5, QFont.Weight.Bold, tabular=True))
        cl.addWidget(stats)

        lbl_out = QLabel(f"Dedicated Output Folder:  {summary.output_dir}")
        lbl_out.setObjectName("MutedLabel")
        lbl_out.setWordWrap(True)
        cl.addWidget(lbl_out)

        rb_n = summary.by_source.get("RECYCLE_BIN", 0)
        fr_n = summary.by_source.get("FRAGMENT_TRASH", 0)
        raw_n = summary.by_source.get("RAW_CARVED", 0)
        lbl_src = QLabel(f"By Source:  Recycle Bin: {rb_n:,}  ·  Fragments / .chk / Trash: {fr_n:,}  ·  Raw Carved: {raw_n:,}")
        lbl_src.setFont(make_ui_font(9.2, QFont.Weight.DemiBold, tabular=True))
        cl.addWidget(lbl_src)

        if summary.by_category:
            cat_str = "  ·  ".join(f"{k.title()}: {v:,}" for k, v in sorted(summary.by_category.items()))
            lbl_cats = QLabel(f"By Category:  {cat_str}")
            lbl_cats.setObjectName("MutedLabel")
            lbl_cats.setWordWrap(True)
            cl.addWidget(lbl_cats)

        if summary.raw_scan_note:
            lbl_raw = QLabel(f"Raw Carving Status:  {summary.raw_scan_note}")
            lbl_raw.setObjectName("MutedLabel")
            lbl_raw.setWordWrap(True)
            cl.addWidget(lbl_raw)

        # RU: quality counts (Best / Poor / Unknown) and the time-box /
        # cancel state — a truncated scan says so plainly, with its
        # scanned share when the total is known.
        by_quality: dict[str, int] = {}
        for rec in summary.records:
            by_quality[str(rec.quality or "UNKNOWN")] = by_quality.get(str(rec.quality or "UNKNOWN"), 0) + 1
        if by_quality:
            q_str = "  ·  ".join(
                f"{k.title()}: {v:,}" for k, v in sorted(by_quality.items())
            )
            lbl_q = QLabel(f"By Quality:  {q_str}")
            lbl_q.setObjectName("MutedLabel")
            lbl_q.setWordWrap(True)
            cl.addWidget(lbl_q)
        if summary.truncated:
            if summary.total_bytes:
                pct_done = 100.0 * summary.scanned_bytes / max(1, summary.total_bytes)
                trunc_txt = (
                    f"Scan incomplete — {pct_done:.0f}% of the drive scanned "
                    f"({format_bytes(summary.scanned_bytes)} of {format_bytes(summary.total_bytes)}). "
                    "Resume to continue from the checkpoint; partial results are kept."
                )
            else:
                trunc_txt = (
                    "Scan incomplete — stopped before the whole drive was read "
                    "(time-box reached or cancelled). Resume to continue from the "
                    "checkpoint; partial results are kept."
                )
            lbl_trunc = QLabel(trunc_txt)
            lbl_trunc.setStyleSheet("color: #F59E0B; font-size: 11px; font-weight: 600;")
            lbl_trunc.setWordWrap(True)
            cl.addWidget(lbl_trunc)
        if summary.safety_warnings:
            for warn in summary.safety_warnings[:3]:
                lbl_w = QLabel(f"⚠  {warn}")
                lbl_w.setStyleSheet("color: #F59E0B; font-size: 11px; font-weight: 600;")
                lbl_w.setWordWrap(True)
                cl.addWidget(lbl_w)

        root.addWidget(card)

        lim = QLabel(
            "Reminder: Files previously erased by SSD TRIM or overwritten on disk cannot be recovered. "
            "Your original drive sectors were never modified."
        )
        lim.setObjectName("MutedLabel")
        lim.setWordWrap(True)
        root.addWidget(lim)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_open = LiquidGlassPill("📁  Open Output Folder", variant="glass", mode=self._mode, min_height=36)
        btn_open.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(summary.output_dir))
            if os.path.isdir(summary.output_dir)
            else None
        )
        btn_row.addWidget(btn_open)
        btn_row.addStretch()

        btn_close = LiquidGlassPill("Close", variant="subtle", mode=self._mode, min_height=36)
        btn_close.clicked.connect(self.reject)
        btn_row.addWidget(btn_close)

        if summary.total_recovered_files > 0:
            self.btn_scan_dedupe = LiquidGlassPill(
                "✦  Merge Recovered Files & Continue to Scan / Deduplicate",
                variant="primary",
                mode=self._mode,
                min_height=36,
            )
            self.btn_scan_dedupe.clicked.connect(self._on_scan_and_dedupe)
            btn_row.addWidget(self.btn_scan_dedupe)
        root.addLayout(btn_row)

    def _on_scan_and_dedupe(self) -> None:
        self.scan_and_dedupe_requested = True
        self.accept()


class PreScanRecoveryGateDialog(QDialog):
    """Pre-Scan Data Recovery Gate — strictly separate from Rollback.

    Asks the user before scanning/deduplication starts whether they want to run
    read-only deleted-data recovery first (staging recovered files safely outside
    the source drive and merging them with the normal dataset before scanning).
    """

    PROMPT_TEXT = (
        "Do you want to recover old deleted data from this drive/device "
        "(including files deleted months or years ago)?"
    )

    def __init__(
        self,
        source_target: str,
        *,
        mode: ThemeMode = ThemeMode.DARK,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._mode = parse_theme_mode(mode)
        self._source_target = os.path.normpath(source_target)
        self.recover_first: bool = False

        self.setWindowTitle("Pre-Scan Data Recovery Gate")
        self.setMinimumWidth(560)
        self.setStyleSheet(build_qss(self._mode))

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 20)
        root.setSpacing(12)

        hdr = QLabel("Recover Old Deleted Data Before Scanning?")
        hdr.setObjectName("PageTitle")
        root.addWidget(hdr)

        prompt_lbl = QLabel(self.PROMPT_TEXT)
        prompt_lbl.setWordWrap(True)
        prompt_lbl.setStyleSheet("font-size: 13.5px; font-weight: 600;")
        root.addWidget(prompt_lbl)

        detail = QLabel(
            f"Target: {self._source_target}\n\n"
            "• If Yes: MitoDAM runs strictly read-only deleted-file recovery (drives, USB/pen drives, "
            "and accessible phone/storage dumps), shows each file's health/recoverability status, stages "
            "recovered copies in a separate output folder (never mutating the source drive), and merges "
            "them with your existing files before scanning & deduplication begin.\n"
            "• If No / Skip: Proceed directly to scanning existing files.\n"
            "• Note: Rollback is separate and only undoes MitoDAM's own move/quarantine actions."
        )
        detail.setObjectName("MutedLabel")
        detail.setWordWrap(True)
        root.addWidget(detail)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch()

        self.btn_skip = LiquidGlassPill("No / Skip — Scan Existing Files", variant="glass", mode=self._mode, min_height=38)
        self.btn_skip.clicked.connect(self._choose_skip)
        self.btn_yes = LiquidGlassPill("Yes — Recover Deleted Data First", variant="primary", mode=self._mode, min_height=38)
        self.btn_yes.clicked.connect(self._choose_recover)
        btn_row.addWidget(self.btn_skip)
        btn_row.addWidget(self.btn_yes)
        root.addLayout(btn_row)

    def _choose_recover(self) -> None:
        self.recover_first = True
        self.accept()

    def _choose_skip(self) -> None:
        self.recover_first = False
        self.accept()

