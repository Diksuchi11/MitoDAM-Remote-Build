"""History & Rollback View: Spatial Liquid Glass Run Cards with One-Click Undo."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRecord, ScanRunRepository
from mitodam.ui.theme.tokens import ThemeMode, format_bytes, parse_theme_mode
from mitodam.ui.widgets.async_loader import run_async
from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel, LiquidGlassPill


class _RunHistoryCard(LiquidGlassPanel):
    """Spacious Liquid Glass card representing a single recorded scan/restructure run."""

    rollbackClicked = Signal(int, int)  # run_id, committed_moves

    def __init__(
        self,
        run: ScanRunRecord,
        committed_moves: int,
        mode: ThemeMode,
    ) -> None:
        super().__init__(mode=mode, radius=22.0, elevation=1, hoverable=True)
        self._run_id = run.run_id
        self._committed = committed_moves
        self.setMinimumHeight(92)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(22, 16, 22, 18)
        lay.setSpacing(18)

        left = QVBoxLayout()
        left.setSpacing(4)

        top = QHBoxLayout()
        lbl_title = QLabel(f"Run #{run.run_id}  ·  {run.root_path}")
        lbl_title.setStyleSheet("font-size: 15px; font-weight: 700;")

        status_col = {
            "COMPLETED": "#34D399",
            "ROLLED_BACK": "#38BDF8",
            "PLANNED": "#A855F7",
            "PAUSED": "#F59E0B",
        }.get(run.status, "#94A3B8")
        lbl_status = QLabel(run.status.replace("_", " ").title())
        lbl_status.setStyleSheet(f"font-size: 12px; font-weight: 700; color: {status_col};")

        top.addWidget(lbl_title)
        top.addSpacing(10)
        top.addWidget(lbl_status)
        top.addStretch()
        left.addLayout(top)

        meta = QLabel(
            f"{run.total_files_found:,} files indexed  ·  {committed_moves:,} committed moves  ·  "
            f"{format_bytes(run.reclaimable_bytes)} reclaimable  ·  {run.updated_utc}"
        )
        meta.setObjectName("MutedLabel")
        left.addWidget(meta)
        lay.addLayout(left, 1)

        self._btn_undo: LiquidGlassPill | None = None
        if committed_moves > 0:
            self._btn_undo = LiquidGlassPill(
                "↺  Undo / Rollback Run",
                variant="danger",
                mode=mode,
                min_height=40,
            )
            self._btn_undo.clicked.connect(lambda: self.rollbackClicked.emit(self._run_id, self._committed))
            lay.addWidget(self._btn_undo)
        else:
            badge = QLabel("Restored" if run.status == "ROLLED_BACK" else "No Disk Changes")
            badge.setObjectName("MutedLabel")
            lay.addWidget(badge)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        super().set_theme_mode(mode)
        if self._btn_undo is not None:
            self._btn_undo.set_theme_mode(mode)


class RollbackHistoryView(QWidget):
    """Calm spatial History & One-Click Rollback view."""

    rollbackRequested = Signal(int)

    def __init__(self, db: DatabaseManager, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._mode = mode
        self._runs = ScanRunRepository(db)
        self._refresh_gen = 0
        self._cards: list[_RunHistoryCard] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 8, 30, 12)
        layout.setSpacing(14)

        hdr = QHBoxLayout()
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        title = QLabel("History & One-Click Rollback")
        title.setObjectName("DisplayTitle")
        sub = QLabel("Every file move & quarantine is journaled in SQLite WAL so you can undo any run byte-for-byte")
        sub.setObjectName("MutedLabel")
        hdr_col.addWidget(title)
        hdr_col.addWidget(sub)
        hdr.addLayout(hdr_col)
        hdr.addStretch()

        self.btn_refresh = LiquidGlassPill("↻  Refresh", variant="glass", mode=mode, min_height=36)
        self.btn_refresh.clicked.connect(self.refresh)
        hdr.addWidget(self.btn_refresh)
        layout.addLayout(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._list_host = QWidget()
        self._list_layout = QVBoxLayout(self._list_host)
        self._list_layout.setContentsMargins(2, 4, 2, 12)
        self._list_layout.setSpacing(12)

        self._empty_panel = LiquidGlassPanel(mode=mode, radius=24.0, elevation=1)
        el = QVBoxLayout(self._empty_panel)
        el.setContentsMargins(30, 40, 30, 40)
        empty_lbl = QLabel("No runs recorded yet.\nScan a drive from the Drives tab to see its full transaction history here.")
        empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_lbl.setObjectName("MutedLabel")
        el.addWidget(empty_lbl)
        self._list_layout.addWidget(self._empty_panel)
        self._list_layout.addStretch()

        scroll.setWidget(self._list_host)
        layout.addWidget(scroll, 1)

    def set_theme_mode(self, mode: ThemeMode | bool) -> None:
        self._mode = parse_theme_mode(mode)
        self.btn_refresh.set_theme_mode(self._mode)
        self._empty_panel.set_theme_mode(self._mode)
        for card in self._cards:
            card.set_theme_mode(self._mode)

    def refresh(self) -> None:
        """Load run history & committed move counts off the UI thread (single GROUP BY query)."""
        self._refresh_gen += 1
        gen = self._refresh_gen

        def _worker():
            runs = self._runs.list_runs(limit=60)
            counts: dict[int, int] = {}
            if runs:
                with self._db.read_cursor() as cur:
                    rows = cur.execute(
                        "SELECT run_id, COUNT(*) AS c FROM transaction_log WHERE status = 'COMMITTED' GROUP BY run_id"
                    ).fetchall()
                counts = {int(r["run_id"]): int(r["c"]) for r in rows}
            return runs, counts

        def _done(res: tuple[list[ScanRunRecord], dict[int, int]]) -> None:
            if gen != self._refresh_gen:
                return
            runs, counts = res
            for card in self._cards:
                self._list_layout.removeWidget(card)
                card.deleteLater()
            self._cards.clear()

            self._empty_panel.setVisible(len(runs) == 0)
            for idx, run in enumerate(runs):
                committed_moves = counts.get(run.run_id, 0)
                card = _RunHistoryCard(run, committed_moves, self._mode)
                card.rollbackClicked.connect(self._confirm_rollback)
                self._list_layout.insertWidget(idx, card)
                self._cards.append(card)

        run_async(_worker, _done)

    def _confirm_rollback(self, run_id: int, committed_moves: int) -> None:
        reply = QMessageBox.question(
            self,
            f"Undo Run #{run_id}",
            f"Restore all {committed_moves:,} moved and quarantined files from Run #{run_id} "
            "back to their exact original paths?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.rollbackRequested.emit(run_id)
