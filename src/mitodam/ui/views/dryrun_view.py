"""Organizer & Preview View: Spatial Before vs. After Liquid Glass Cards & Atomic Commit."""

from __future__ import annotations

import csv
import os
from collections import defaultdict

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QSplitter,
    QStackedWidget,
    QTableView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mitodam.core.transaction_manager import DryRunSummary
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository
from mitodam.ui.models.sql_models import DryRunPlanModel
from mitodam.ui.theme.tokens import ThemeMode, format_bytes, parse_theme_mode
from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel, LiquidGlassPill


class DryRunPreviewView(QWidget):
    """Zero-byte-moved Dry-Run Preview featuring Before vs. After spatial glass cards."""

    commitRequested = Signal(int)

    def __init__(self, db: DatabaseManager, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._mode = mode
        self._runs = ScanRunRepository(db)
        self._run_id: int | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 8, 30, 12)
        layout.setSpacing(14)

        # Header + View Mode Pills
        hdr = QHBoxLayout()
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        title = QLabel("Organizer & Dry-Run Preview")
        title.setObjectName("DisplayTitle")
        sub = QLabel("Zero bytes moved yet — inspect the proposed Before & After hierarchy before applying")
        sub.setObjectName("MutedLabel")
        hdr_col.addWidget(title)
        hdr_col.addWidget(sub)
        hdr.addLayout(hdr_col)
        hdr.addStretch()

        self.btn_view_cards = LiquidGlassPill("Before / After Cards", variant="glass", mode=mode, min_height=36)
        self.btn_view_table = LiquidGlassPill("Detailed Checklist", variant="glass", mode=mode, min_height=36)
        self.btn_view_cards.set_selected(True)
        self.btn_view_cards.clicked.connect(lambda: self._switch_view(0))
        self.btn_view_table.clicked.connect(lambda: self._switch_view(1))

        self.btn_export = LiquidGlassPill("Export CSV", variant="glass", mode=mode, min_height=36)
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_csv)

        hdr.addWidget(self.btn_view_cards)
        hdr.addWidget(self.btn_view_table)
        hdr.addWidget(self.btn_export)
        layout.addLayout(hdr)

        # Impact Hero Strip
        self._hero_panel = LiquidGlassPanel(mode=mode, radius=22.0, elevation=1)
        h_lay = QHBoxLayout(self._hero_panel)
        h_lay.setContentsMargins(24, 14, 24, 16)
        h_lay.setSpacing(28)

        self.kpi_reorg = self._make_stat("Files to Organize", "0")
        self.kpi_quar = self._make_stat("Safe Quarantine", "0")
        self.kpi_repaired = self._make_stat("EXIF / Dates Repaired", "0", accent="#38BDF8")
        self.kpi_saved = self._make_stat("Space Reclaimed", "0 B", accent="#34D399")
        h_lay.addWidget(self.kpi_reorg)
        h_lay.addWidget(self.kpi_quar)
        h_lay.addWidget(self.kpi_repaired)
        h_lay.addWidget(self.kpi_saved)
        h_lay.addStretch()

        self.btn_commit = LiquidGlassPill(
            "✦  Apply & Restructure Drive",
            variant="primary",
            mode=mode,
            min_height=46,
        )
        self.btn_commit.setEnabled(False)
        self.btn_commit.clicked.connect(self._on_commit)
        h_lay.addWidget(self.btn_commit)
        layout.addWidget(self._hero_panel)

        # Stacked View: 0 = Side-by-Side Before/After Glass Cards, 1 = Virtualized Checklist
        self._view_stack = QStackedWidget()

        # Page 0: Before vs. After Spatial Glass Cards
        cards_page = QWidget()
        cp_lay = QVBoxLayout(cards_page)
        cp_lay.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(14)

        self._before_panel = LiquidGlassPanel(mode=mode, radius=24.0, elevation=1)
        bl = QVBoxLayout(self._before_panel)
        bl.setContentsMargins(20, 18, 20, 18)
        bl.setSpacing(10)
        b_lbl = QLabel("BEFORE  ·  Current Drive Folders")
        b_lbl.setObjectName("SectionTitle")
        self.before_tree = QTreeWidget()
        self.before_tree.setHeaderLabels(["Folder / Files", "Count", "Size"])
        self.before_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.before_tree.setIndentation(18)
        bl.addWidget(b_lbl)
        bl.addWidget(self.before_tree, 1)

        self._after_panel = LiquidGlassPanel(mode=mode, radius=24.0, elevation=1)
        self._after_panel.set_active(True)
        al = QVBoxLayout(self._after_panel)
        al.setContentsMargins(20, 18, 20, 18)
        al.setSpacing(10)
        a_lbl = QLabel("AFTER  ·  Clean Event Hierarchy & Safe Recovery")
        a_lbl.setObjectName("SectionTitle")
        self.after_tree = QTreeWidget()
        self.after_tree.setHeaderLabels(["Proposed Destination", "Count", "Size"])
        self.after_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.after_tree.setIndentation(18)
        al.addWidget(a_lbl)
        al.addWidget(self.after_tree, 1)

        splitter.addWidget(self._before_panel)
        splitter.addWidget(self._after_panel)
        splitter.setSizes([520, 520])
        cp_lay.addWidget(splitter, 1)
        self._view_stack.addWidget(cards_page)

        # Page 1: Virtualized Detailed Checklist Table (for power review of 500K+ items)
        self._table_panel = LiquidGlassPanel(mode=mode, radius=24.0, elevation=1)
        tl = QVBoxLayout(self._table_panel)
        tl.setContentsMargins(18, 16, 18, 16)
        self.plan_model = DryRunPlanModel(db, self)
        self.plan_table = QTableView()
        self.plan_table.setModel(self.plan_model)
        self.plan_table.setShowGrid(False)
        self.plan_table.verticalHeader().setVisible(False)
        self.plan_table.verticalHeader().setDefaultSectionSize(34)
        self.plan_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.plan_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        tl.addWidget(self.plan_table, 1)
        self._view_stack.addWidget(self._table_panel)

        layout.addWidget(self._view_stack, 1)

        self.lbl_target_info = QLabel("Safe Quarantine Guarantee: Duplicates move to _MitoDAM_Archive_Recovery — never deleted.")
        self.lbl_target_info.setObjectName("MutedLabel")
        layout.addWidget(self.lbl_target_info)

    def _make_stat(self, label: str, value: str, *, accent: str | None = None) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        l1 = QLabel(label)
        l1.setObjectName("MutedLabel")
        l2 = QLabel(value)
        l2.setObjectName("MetricValue")
        if accent:
            l2.setStyleSheet(f"font-size: 24px; font-weight: 800; color: {accent};")
        w._val = l2  # type: ignore[attr-defined]
        lay.addWidget(l1)
        lay.addWidget(l2)
        return w

    def _switch_view(self, index: int) -> None:
        self._view_stack.setCurrentIndex(index)
        self.btn_view_cards.set_selected(index == 0)
        self.btn_view_table.set_selected(index == 1)

    def set_theme_mode(self, mode: ThemeMode | bool) -> None:
        self._mode = parse_theme_mode(mode)
        for panel in (self._hero_panel, self._before_panel, self._after_panel, self._table_panel):
            panel.set_theme_mode(self._mode)
        for pill in (self.btn_view_cards, self.btn_view_table, self.btn_export, self.btn_commit):
            pill.set_theme_mode(self._mode)

    def load_run(
        self,
        run_id: int,
        summary: DryRunSummary | None = None,
        *,
        metadata_summary=None,
    ) -> None:
        self._run_id = run_id
        self.plan_model.set_run(run_id)
        self._populate_before_after_trees(run_id)

        if metadata_summary is not None:
            tot_rep = (
                int(getattr(metadata_summary, "repaired_majority", 0))
                + int(getattr(metadata_summary, "repaired_visual", 0))
                + int(getattr(metadata_summary, "repaired_folder", 0))
            )
            outliers = int(getattr(metadata_summary, "repaired_outliers", 0))
            rep_txt = f"{tot_rep:,} ({outliers} outlier{'s' if outliers != 1 else ''})" if outliers > 0 else f"{tot_rep:,}"
            self.kpi_repaired._val.setText(rep_txt)  # type: ignore[attr-defined]
        else:
            with self._db.read_cursor() as cur:
                rep_row = cur.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM files
                    WHERE run_id = ? AND timestamp_source IN ('REPAIRED_MAJORITY', 'REPAIRED_VISUAL', 'REPAIRED_FOLDER')
                    """,
                    (run_id,),
                ).fetchone()
            self.kpi_repaired._val.setText(f"{int(rep_row['cnt'] or 0):,}")  # type: ignore[attr-defined]

        if summary is not None:
            self.kpi_reorg._val.setText(f"{summary.move_rename_count:,}")  # type: ignore[attr-defined]
            self.kpi_quar._val.setText(f"{summary.quarantine_count:,}")  # type: ignore[attr-defined]
            self.kpi_saved._val.setText(format_bytes(summary.bytes_reclaimed_quarantine))  # type: ignore[attr-defined]
            self.lbl_target_info.setText(
                f"Android Naming: YYYYMMDD_HHMMSS.<ext>  ·  Target: {summary.target_root}  ·  Recovery Vault: {summary.recovery_root}"
            )
            has_work = (summary.move_rename_count + summary.quarantine_count) > 0
            self.btn_commit.setEnabled(has_work)
            self.btn_export.setEnabled(True)
        else:
            with self._db.read_cursor() as cur:
                row = cur.execute(
                    """
                    SELECT
                        SUM(CASE WHEN action_type='MOVE_RENAME' THEN 1 ELSE 0 END) AS moves,
                        SUM(CASE WHEN action_type='QUARANTINE' THEN 1 ELSE 0 END) AS quars,
                        COALESCE(SUM(bytes_reclaimed), 0) AS saved
                    FROM plan_items
                    WHERE run_id = ? AND is_enabled = 1
                    """,
                    (run_id,),
                ).fetchone()
            moves = int(row["moves"] or 0)
            quars = int(row["quars"] or 0)
            saved = int(row["saved"] or 0)
            self.kpi_reorg._val.setText(f"{moves:,}")  # type: ignore[attr-defined]
            self.kpi_quar._val.setText(f"{quars:,}")  # type: ignore[attr-defined]
            self.kpi_saved._val.setText(format_bytes(saved))  # type: ignore[attr-defined]
            self.btn_commit.setEnabled((moves + quars) > 0)
            self.btn_export.setEnabled((moves + quars) > 0)

    def _populate_before_after_trees(self, run_id: int) -> None:
        self.before_tree.clear()
        self.after_tree.clear()

        with self._db.read_cursor() as cur:
            rows = cur.execute(
                """
                SELECT action_type, src_path, dst_path, bytes_affected
                FROM plan_items
                WHERE run_id = ? AND is_enabled = 1 AND action_type != 'SKIP'
                LIMIT 25000
                """,
                (run_id,),
            ).fetchall()

        before_dirs: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
        after_dirs: dict[str, list[tuple[str, int, str]]] = defaultdict(list)

        for r in rows:
            act = str(r["action_type"])
            src = str(r["src_path"])
            dst = str(r["dst_path"])
            sz = int(r["bytes_affected"])
            before_dirs[os.path.dirname(src)].append((os.path.basename(src), sz, act))
            after_dirs[os.path.dirname(dst)].append((os.path.basename(dst), sz, act))

        self._fill_tree(self.before_tree, before_dirs)
        self._fill_tree(self.after_tree, after_dirs)

    @staticmethod
    def _fill_tree(tree: QTreeWidget, grouped: dict[str, list[tuple[str, int, str]]]) -> None:
        for folder in sorted(grouped.keys()):
            items = grouped[folder]
            total_sz = sum(x[1] for x in items)
            parent = QTreeWidgetItem([folder, f"{len(items):,}", format_bytes(total_sz)])
            for fname, sz, act in items[:25]:
                tag = "  [Recovery Vault]" if act == "QUARANTINE" else ""
                QTreeWidgetItem(parent, [f"{fname}{tag}", "1", format_bytes(sz)])
            if len(items) > 25:
                QTreeWidgetItem(parent, [f"… and {len(items) - 25:,} more files", "", ""])
            tree.addTopLevelItem(parent)
        if tree.topLevelItemCount() <= 12:
            tree.expandAll()

    def _on_commit(self) -> None:
        if self._run_id is None:
            return
        reply = QMessageBox.question(
            self,
            "Apply Drive Restructuring",
            "Apply this Dry-Run plan now?\n\n"
            "• Duplicates move safely into _MitoDAM_Archive_Recovery (never deleted).\n"
            "• Every move is logged in SQLite WAL for One-Click Rollback.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.btn_commit.setEnabled(False)
            self.commitRequested.emit(self._run_id)

    def _export_csv(self) -> None:
        if self._run_id is None:
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Dry-Run Preview Report",
            f"MitoDAM_DryRun_Run{self._run_id}.csv",
            "CSV Files (*.csv)",
        )
        if not out_path:
            return
        with self._db.read_cursor() as cur:
            rows = cur.execute(
                """
                SELECT action_type, is_enabled, src_path, dst_path, bytes_affected, bytes_reclaimed
                FROM plan_items
                WHERE run_id = ?
                ORDER BY plan_id ASC
                """,
                (self._run_id,),
            ).fetchall()
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Action", "Enabled", "Before_Path", "After_Path", "Bytes_Affected", "Bytes_Reclaimed"])
            for r in rows:
                writer.writerow([
                    r["action_type"],
                    r["is_enabled"],
                    r["src_path"],
                    r["dst_path"],
                    r["bytes_affected"],
                    r["bytes_reclaimed"],
                ])
        QMessageBox.information(self, "Export Complete", f"Dry-Run report saved to:\n{out_path}")
