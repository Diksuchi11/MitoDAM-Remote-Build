"""Smart Dedupe Studio: 3-Stage Visual Identity Engine (75%-100% Slider, Match Badges & Actions)."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QScrollArea,
    QSlider,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from mitodam.platform.win32_paths import join_rel_path
from mitodam.config import AppSettings
from mitodam.core.deduplicator import DeduplicationEngine, explain_keeper_choice
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository
from mitodam.ui.models.sql_models import DuplicateGroupModel
from mitodam.ui.theme.tokens import (
    ThemeMode,
    format_bytes,
    make_ui_font,
    parse_theme_mode,
)
from mitodam.ui.widgets.async_loader import THUMB_LOADER, run_async
from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel, LiquidGlassPill
from mitodam.workers.vision_embedder import get_cached_accelerator_info


class _ComparisonAssetCard(LiquidGlassPanel):
    """Large visual comparison card with rounded preview, metadata, and Keep Original pill."""

    keepClicked = Signal(int)  # file_id

    def __init__(
        self,
        *,
        file_id: int,
        full_path: str,
        rel_path: str,
        filename: str,
        size_bytes: int,
        width: int | None,
        height: int | None,
        resolved_date: str | None,
        is_keeper: bool,
        keeper_reason: str = "",
        quality_summary: str = "",
        mode: ThemeMode,
    ) -> None:
        super().__init__(mode=mode, radius=22.0, elevation=1, hoverable=True)
        self._file_id = file_id
        self.set_active(is_keeper)
        self.setMinimumWidth(220)
        self.setMaximumWidth(290)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(8)

        badge_text = (
            "★  Best Photo Original (Keeping)"
            if (is_keeper and quality_summary)
            else ("★  AI-Suggested Original (Keeping)" if is_keeper else "Duplicate → Safe Quarantine")
        )
        badge = QLabel(badge_text)
        badge.setStyleSheet(
            "font-size: 11px; font-weight: 700; color: #34D399;"
            if is_keeper
            else "font-size: 11px; font-weight: 600; color: #F59E0B;"
        )
        lay.addWidget(badge)

        thumb = QLabel()
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setFixedHeight(144)
        thumb.setStyleSheet("border-radius: 14px; background: rgba(0, 0, 0, 0.22);")
        fb = os.path.splitext(filename)[1].upper().lstrip(".") or "FILE"
        THUMB_LOADER.request(thumb, full_path, 248, 140, fallback_text=fb, crop_fill=False)
        lay.addWidget(thumb)

        lbl_name = QLabel(filename)
        lbl_name.setObjectName("CardTitle")
        lbl_name.setWordWrap(True)
        lay.addWidget(lbl_name)

        if quality_summary:
            has_warn = "⚠" in quality_summary
            lbl_qual = QLabel(f"✦ {quality_summary}" if not has_warn else quality_summary)
            lbl_qual.setStyleSheet(
                "font-size: 10.5px; font-weight: 700; color: #F59E0B; "
                "background: rgba(245, 158, 11, 22); border-radius: 8px; padding: 4px 8px;"
                if has_warn
                else "font-size: 10.5px; font-weight: 700; color: #34D399; "
                "background: rgba(52, 211, 153, 22); border-radius: 8px; padding: 4px 8px;"
            )
            lbl_qual.setWordWrap(True)
            lay.addWidget(lbl_qual)

        res_txt = f"{width}×{height}" if width and height else "Binary / Media"
        dt_txt = str(resolved_date or "Undated")[:10]
        lbl_meta = QLabel(f"{res_txt}  ·  {format_bytes(size_bytes)}  ·  {dt_txt}")
        lbl_meta.setFont(make_ui_font(9.0, QFont.Weight.Normal, tabular=True))
        lbl_meta.setObjectName("MutedLabel")
        lay.addWidget(lbl_meta)

        if keeper_reason:
            lbl_reason = QLabel(keeper_reason)
            lbl_reason.setStyleSheet("font-size: 10px; font-weight: 600; color: #38BDF8;")
            lbl_reason.setWordWrap(True)
            lay.addWidget(lbl_reason)

        lbl_path = QLabel(rel_path)
        lbl_path.setObjectName("MutedLabel")
        lbl_path.setWordWrap(True)
        lay.addWidget(lbl_path)

        lay.addStretch()

        self._btn_keep = LiquidGlassPill(
            "★ Keeping This Original" if is_keeper else "Switch Keeper to This File",
            variant="subtle" if is_keeper else "glass",
            mode=mode,
            min_height=34,
        )
        self._btn_keep.setEnabled(not is_keeper)
        self._btn_keep.clicked.connect(lambda: self.keepClicked.emit(self._file_id))
        lay.addWidget(self._btn_keep)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        super().set_theme_mode(mode)
        self._btn_keep.set_theme_mode(mode)


class DedupeStudioView(QWidget):
    """3-Stage Visual Identity Dedupe Studio with 75%-100% slider, Match Badges & Actions."""

    thresholdChangedAndReclustered = Signal(int, float, int)  # run_id, threshold, total_reclaimable
    rebuildPlanRequested = Signal(int)

    def __init__(
        self,
        db: DatabaseManager,
        mode: ThemeMode = ThemeMode.LIQUID,
        *,
        settings: AppSettings | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._db = db
        self._mode = mode
        self._settings = settings or AppSettings()
        self._runs = ScanRunRepository(db)
        self._dedup_engine: DeduplicationEngine | None = None
        self._run_id: int | None = None
        self._run_root: str = ""
        self._current_group_id: int | None = None
        self._active_filter: str | None = None
        self._scope_categories: tuple[str, ...] | None = None
        self._member_cards: list[_ComparisonAssetCard] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 6, 30, 10)
        layout.setSpacing(12)

        # Header + Filter Pills + Hardware Accelerator Badge
        hdr = QHBoxLayout()
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        title = QLabel("Smart Dedupe Studio")
        title.setObjectName("DisplayTitle")
        self._lbl_accel = QLabel("⚡ Hardware Priority: NPU → GPU → CPU (initializing…)")
        self._lbl_accel.setObjectName("MutedLabel")
        self._lbl_accel.setWordWrap(True)
        hdr_col.addWidget(title)
        hdr_col.addWidget(self._lbl_accel)
        hdr.addLayout(hdr_col)
        run_async(
            lambda: get_cached_accelerator_info(self._settings.resolved_vision_tier_override),
            self._apply_accel_info,
        )
        hdr.addStretch()

        self.btn_filter_all = LiquidGlassPill("All Clusters", variant="glass", mode=mode, min_height=36)
        self.btn_filter_exact = LiquidGlassPill("100% Exact", variant="glass", mode=mode, min_height=36)
        self.btn_filter_visual = LiquidGlassPill("Visual Identity", variant="glass", mode=mode, min_height=36)
        self.btn_filter_all.set_selected(True)
        self.btn_filter_all.clicked.connect(lambda: self._apply_filter(None))
        self.btn_filter_exact.clicked.connect(lambda: self._apply_filter("EXACT"))
        self.btn_filter_visual.clicked.connect(lambda: self._apply_filter("VISUAL"))
        hdr.addWidget(self.btn_filter_all)
        hdr.addWidget(self.btn_filter_exact)
        hdr.addWidget(self.btn_filter_visual)
        layout.addLayout(hdr)

        # How Deduplication Works & Action Controls + Live 75%-100% Slider Bar
        self._controls_panel = LiquidGlassPanel(mode=mode, radius=22.0, elevation=1)
        cp_lay = QVBoxLayout(self._controls_panel)
        cp_lay.setContentsMargins(20, 12, 20, 14)
        cp_lay.setSpacing(10)

        # Row 1: Decisive Precision Tier Presets + Guardrail Toggles + Tier Counts
        tier_row = QHBoxLayout()
        tier_row.setSpacing(8)
        tier_lbl = QLabel("Precision Tier:")
        tier_lbl.setStyleSheet("font-weight: 700;")
        self.btn_tier_exact = LiquidGlassPill("100% Exact / Pixel", variant="glass", mode=mode, min_height=32)
        self.btn_tier_90 = LiquidGlassPill("97% Burst / Near-Dup", variant="glass", mode=mode, min_height=32)
        self.btn_tier_70 = LiquidGlassPill("85% Broad Visual", variant="glass", mode=mode, min_height=32)
        self.btn_tier_90.set_selected(True)
        self.btn_tier_exact.clicked.connect(lambda: self._select_precision_tier(100, filter_exact_only=True))
        self.btn_tier_90.clicked.connect(lambda: self._select_precision_tier(97, filter_exact_only=False))
        self.btn_tier_70.clicked.connect(lambda: self._select_precision_tier(85, filter_exact_only=False))

        self.btn_toggle_same_day = LiquidGlassPill("Same-Day Guardrail", variant="subtle", mode=mode, min_height=30)
        self.btn_toggle_same_day.set_selected(self._settings.dedupe_same_day_bias)
        self.btn_toggle_same_day.setToolTip(
            "When enabled, distinct photos taken on different days require near-identical visual agreement."
        )
        self.btn_toggle_same_day.clicked.connect(self._on_toggle_same_day_bias)

        self.lbl_tier_counts = QLabel("Exact Byte: 0 · Exact Pixel: 0 · Visual: 0")
        self.lbl_tier_counts.setFont(make_ui_font(9.0, QFont.Weight.DemiBold, tabular=True))
        self.lbl_tier_counts.setObjectName("MutedLabel")

        tier_row.addWidget(tier_lbl)
        tier_row.addWidget(self.btn_tier_exact)
        tier_row.addWidget(self.btn_tier_90)
        tier_row.addWidget(self.btn_tier_70)
        tier_row.addWidget(self.btn_toggle_same_day)
        tier_row.addStretch()
        tier_row.addWidget(self.lbl_tier_counts)
        cp_lay.addLayout(tier_row)

        sl_row = QHBoxLayout()
        sl_row.setSpacing(12)
        sl_lbl = QLabel("Fine-Tune Visual Threshold (70%–100%):")
        sl_lbl.setStyleSheet("font-weight: 600;")
        init_pct = int(round(self._settings.resolved_dedupe_threshold_pct))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(70, 100)
        self.slider.setValue(init_pct)
        self.lbl_slider_val = QLabel(f"{init_pct}%")
        self.lbl_slider_val.setFont(make_ui_font(12.0, QFont.Weight.Bold, tabular=True))
        self.lbl_slider_val.setFixedWidth(48)
        self.slider.valueChanged.connect(lambda v: self.lbl_slider_val.setText(f"{v}%"))
        self.slider.sliderReleased.connect(self._on_slider_released)

        self.lbl_savings = QLabel("Reclaimable: 0 B")
        self.lbl_savings.setFont(make_ui_font(10.5, QFont.Weight.Bold, tabular=True))
        self.lbl_savings.setStyleSheet("color: #34D399;")

        sl_row.addWidget(sl_lbl)
        sl_row.addWidget(self.slider, 1)
        sl_row.addWidget(self.lbl_slider_val)
        sl_row.addSpacing(10)
        sl_row.addWidget(self.lbl_savings)
        cp_lay.addLayout(sl_row)

        # Row 2: How Deduplication Works + Direct Action Controls (including Opt-In Cloud Vision)
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.lbl_how = QLabel(
            "Best Photo visual ranking (sharpness, exposure, resolution, EXIF & eyes-open quality) · Instant keeper override · Safe Quarantine only."
        )
        self.lbl_how.setObjectName("MutedLabel")
        self.lbl_how.setWordWrap(True)

        self.btn_auto_best = LiquidGlassPill("★ Accept AI Keepers", variant="glass", mode=mode, min_height=36)
        self.btn_auto_best.setEnabled(False)
        self.btn_auto_best.clicked.connect(self._on_auto_select_best)

        self.btn_keep_both = LiquidGlassPill("Keep Both / All", variant="glass", mode=mode, min_height=36)
        self.btn_keep_both.setEnabled(False)
        self.btn_keep_both.clicked.connect(self._on_keep_all)

        self.btn_cloud_verify = LiquidGlassPill("☁ Cloud Verify", variant="glass", mode=mode, min_height=36)
        self.btn_cloud_verify.setEnabled(False)
        self.btn_cloud_verify.clicked.connect(self._on_cloud_verify)

        self.btn_refresh_plan = LiquidGlassPill("Lock Counts → Repair EXIF & Sort →", variant="primary", mode=mode, min_height=36)
        self.btn_refresh_plan.setEnabled(False)
        self.btn_refresh_plan.clicked.connect(
            lambda: self.rebuildPlanRequested.emit(self._run_id) if self._run_id else None
        )

        act_row.addWidget(self.lbl_how, 1)
        act_row.addWidget(self.btn_auto_best)
        act_row.addWidget(self.btn_keep_both)
        act_row.addWidget(self.btn_cloud_verify)
        act_row.addWidget(self.btn_refresh_plan)
        cp_lay.addLayout(act_row)
        layout.addWidget(self._controls_panel)

        # Split: Duplicate Clusters Table | Visual Side-by-Side Comparison Stage
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(12)

        self._groups_panel = LiquidGlassPanel(mode=mode, radius=24.0, elevation=1)
        g_lay = QVBoxLayout(self._groups_panel)
        g_lay.setContentsMargins(16, 16, 16, 16)
        g_hdr = QLabel("Duplicate Clusters & Match Reasons")
        g_hdr.setObjectName("SectionTitle")
        g_lay.addWidget(g_hdr)

        self.group_model = DuplicateGroupModel(db, self)
        self.group_table = QTableView()
        self.group_table.setModel(self.group_model)
        self.group_table.setShowGrid(False)
        self.group_table.verticalHeader().setVisible(False)
        self.group_table.verticalHeader().setDefaultSectionSize(38)
        self.group_table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.group_table.setSelectionMode(QTableView.SelectionMode.SingleSelection)
        self.group_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.group_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.group_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.group_table.selectionModel().currentRowChanged.connect(self._on_group_selected)
        g_lay.addWidget(self.group_table, 1)
        splitter.addWidget(self._groups_panel)

        self._stage_panel = LiquidGlassPanel(mode=mode, radius=24.0, elevation=1)
        st_lay = QVBoxLayout(self._stage_panel)
        st_lay.setContentsMargins(20, 16, 20, 16)
        st_lay.setSpacing(10)

        stage_hdr_row = QHBoxLayout()
        st_hdr = QLabel("Side-by-Side Visual Comparison")
        st_hdr.setObjectName("SectionTitle")
        self.lbl_match_badge = QLabel("")
        self.lbl_match_badge.setStyleSheet(
            "font-size: 12px; font-weight: 700; color: #38BDF8; "
            "background: rgba(56, 189, 248, 32); border-radius: 10px; padding: 4px 10px;"
        )
        self.lbl_match_badge.setVisible(False)
        stage_hdr_row.addWidget(st_hdr)
        stage_hdr_row.addStretch()
        stage_hdr_row.addWidget(self.lbl_match_badge)
        st_lay.addLayout(stage_hdr_row)

        self._cards_scroll = QScrollArea()
        self._cards_scroll.setWidgetResizable(True)
        self._cards_host = QWidget()
        self._cards_layout = QHBoxLayout(self._cards_host)
        self._cards_layout.setContentsMargins(4, 4, 4, 8)
        self._cards_layout.setSpacing(14)

        self._empty_label = QLabel(
            "Run a drive scan or select a duplicate cluster to compare photos side-by-side.\n"
            "Adjust the 75%–100% slider live to tune cropped, rotated, and burst-shot grouping."
        )
        self._empty_label.setObjectName("MutedLabel")
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._cards_layout.addWidget(self._empty_label, 1)

        self._cards_scroll.setWidget(self._cards_host)
        st_lay.addWidget(self._cards_scroll, 1)

        splitter.addWidget(self._stage_panel)
        splitter.setSizes([410, 650])
        layout.addWidget(splitter, 1)

    def set_theme_mode(self, mode: ThemeMode | bool) -> None:
        self._mode = parse_theme_mode(mode)
        for panel in (self._controls_panel, self._groups_panel, self._stage_panel):
            panel.set_theme_mode(self._mode)
        for pill in (
            self.btn_filter_all,
            self.btn_filter_exact,
            self.btn_filter_visual,
            self.btn_tier_exact,
            self.btn_tier_90,
            self.btn_tier_70,
            self.btn_toggle_same_day,
            self.btn_auto_best,
            self.btn_keep_both,
            self.btn_cloud_verify,
            self.btn_refresh_plan,
        ):
            pill.set_theme_mode(self._mode)
        for card in self._member_cards:
            card.set_theme_mode(self._mode)

    @property
    def _dedup(self) -> DeduplicationEngine:
        if self._dedup_engine is None:
            self._dedup_engine = DeduplicationEngine(self._db, self._settings)
        return self._dedup_engine

    def _apply_accel_info(self, info) -> None:
        accel_txt = f"⚡ Active: {info.display_label}"
        if info.fallback_reason:
            accel_txt += f"  ({info.fallback_reason})"
        self._lbl_accel.setText(accel_txt)

    def _select_precision_tier(self, threshold_pct: int, *, filter_exact_only: bool) -> None:
        self.btn_tier_exact.set_selected(filter_exact_only)
        self.btn_tier_90.set_selected(not filter_exact_only and 95 <= threshold_pct <= 99)
        self.btn_tier_70.set_selected(not filter_exact_only and threshold_pct <= 88)
        self._settings.dedupe_tier_preset = (
            "EXACT_ONLY" if filter_exact_only else ("HIGH_PRECISION" if threshold_pct >= 94 else "BROAD_VISUAL")
        )
        self._settings.similarity_threshold = float(threshold_pct)
        self._settings.dedupe_visual_threshold = round(threshold_pct / 100.0, 4)
        self.slider.blockSignals(True)
        self.slider.setValue(threshold_pct)
        self.lbl_slider_val.setText(f"{threshold_pct}%")
        self.slider.blockSignals(False)
        if filter_exact_only:
            self._apply_filter("EXACT")
        else:
            self._apply_filter(None)
            self._on_slider_released()

    def _on_toggle_same_day_bias(self) -> None:
        self._settings.dedupe_same_day_bias = not self._settings.dedupe_same_day_bias
        self.btn_toggle_same_day.set_selected(self._settings.dedupe_same_day_bias)
        self._on_slider_released()

    def _refresh_tier_counts(self) -> None:
        if self._run_id is None:
            self.lbl_tier_counts.setText("Exact Byte: 0 · Exact Pixel: 0 · Visual: 0")
            return
        with self._db.read_cursor() as cur:
            row = cur.execute(
                """
                SELECT
                    SUM(CASE WHEN match_reason = '100% Exact Byte Match' THEN 1 ELSE 0 END) AS eb,
                    SUM(CASE WHEN match_reason = '100% Exact Pixel Match' THEN 1 ELSE 0 END) AS ep,
                    SUM(CASE WHEN match_type = 'VISUAL' THEN 1 ELSE 0 END) AS vis
                FROM duplicate_groups
                WHERE run_id = ?
                """,
                (self._run_id,),
            ).fetchone()
        eb = int(row["eb"] or 0)
        ep = int(row["ep"] or 0)
        vis = int(row["vis"] or 0)
        self.lbl_tier_counts.setText(f"Exact Byte: {eb:,}  ·  Exact Pixel: {ep:,}  ·  Visual: {vis:,}")

    def load_run(self, run_id: int, *, scope_categories: tuple[str, ...] | list[str] | None = None) -> None:
        self._run_id = run_id
        self._scope_categories = tuple(scope_categories) if scope_categories else None
        run = self._runs.get_run(run_id)
        if run:
            self._run_root = run.root_path
            val = max(70, min(100, int(round(run.similarity_threshold))))
            self.slider.blockSignals(True)
            self.slider.setValue(val)
            self.lbl_slider_val.setText(f"{val}%")
            self.slider.blockSignals(False)
            self.btn_tier_exact.set_selected(val == 100 and self._active_filter == "EXACT")
            self.btn_tier_90.set_selected(95 <= val <= 99 and self._active_filter is None)
            self.btn_tier_70.set_selected(val <= 88 and self._active_filter is None)
            self.lbl_savings.setText(f"Reclaimable: {format_bytes(run.reclaimable_bytes)}")
            self.btn_refresh_plan.setEnabled(True)
            self.btn_auto_best.setEnabled(True)
        self._refresh_tier_counts()
        self.group_model.set_run(run_id, match_filter=self._active_filter)
        self._clear_cards()
        if self.group_model.rowCount() > 0:
            self.group_table.selectRow(0)

    def _apply_filter(self, match_type: str | None) -> None:
        self._active_filter = match_type
        self.btn_filter_all.set_selected(match_type is None)
        self.btn_filter_exact.set_selected(match_type == "EXACT")
        self.btn_filter_visual.set_selected(match_type == "VISUAL")
        self.group_model.set_run(self._run_id, match_filter=match_type)

    def _on_slider_released(self) -> None:
        if self._run_id is None:
            return
        threshold = float(self.slider.value())
        self._settings.similarity_threshold = threshold
        self._settings.dedupe_visual_threshold = round(threshold / 100.0, 4)
        self.btn_tier_exact.set_selected(int(threshold) == 100 and self._active_filter == "EXACT")
        self.btn_tier_90.set_selected(95 <= int(threshold) <= 99 and self._active_filter is None)
        self.btn_tier_70.set_selected(int(threshold) <= 88 and self._active_filter is None)
        self._dedup.recluster_visual_at_threshold(
            self._run_id,
            threshold,
            categories=self._scope_categories,
            same_day_bias=self._settings.dedupe_same_day_bias,
        )
        run = self._runs.get_run(self._run_id)
        total_reclaimable = run.reclaimable_bytes if run else 0
        self.lbl_savings.setText(f"Reclaimable: {format_bytes(total_reclaimable)}")
        self._refresh_tier_counts()
        self.group_model.set_run(self._run_id, match_filter=self._active_filter)
        self._clear_cards()
        if self.group_model.rowCount() > 0:
            self.group_table.selectRow(0)
        self.thresholdChangedAndReclustered.emit(self._run_id, threshold, total_reclaimable)

    def _on_group_selected(self, current, _previous) -> None:
        if not current.isValid() or self._run_id is None:
            self.btn_keep_both.setEnabled(False)
            self.btn_cloud_verify.setEnabled(False)
            return
        info = self.group_model.group_info_at(current.row())
        if info is None:
            return
        gid = int(info["group_id"])
        self._current_group_id = gid
        self.btn_keep_both.setEnabled(True)
        self.btn_cloud_verify.setEnabled(info.get("match_type") == "VISUAL")
        reason = str(info.get("match_reason") or (
            "100% Exact Byte Match" if info["match_type"] == "EXACT"
            else f"{float(info['similarity_score']):.0f}% Visual Match"
        ))
        self.lbl_match_badge.setText(f"✦  {reason}")
        self.lbl_match_badge.setVisible(True)
        self._populate_members(gid)

    def _clear_cards(self) -> None:
        for c in self._member_cards:
            self._cards_layout.removeWidget(c)
            c.deleteLater()
        self._member_cards.clear()
        self._empty_label.setVisible(True)
        self.lbl_match_badge.setVisible(False)
        self.btn_keep_both.setEnabled(False)
        self.btn_cloud_verify.setEnabled(False)

    def _populate_members(self, group_id: int) -> None:
        for c in self._member_cards:
            self._cards_layout.removeWidget(c)
            c.deleteLater()
        self._member_cards.clear()

        with self._db.read_cursor() as cur:
            rows = cur.execute(
                """
                SELECT file_id, rel_path, filename, extension, category, is_screenshot, size_bytes,
                       width, height, duration_ms, video_bitrate_kbps, camera_model,
                       exif_datetime, resolved_datetime, gps_lat, is_keeper, keeper_score, quality_summary
                FROM files
                WHERE run_id = ?
                  AND (
                      dup_group_id = ?
                      OR file_id = (SELECT keeper_file_id FROM duplicate_groups WHERE group_id = ?)
                  )
                ORDER BY is_keeper DESC, keeper_score DESC
                """,
                (self._run_id, group_id, group_id),
            ).fetchall()

        if not rows:
            self._empty_label.setVisible(True)
            return

        self._empty_label.setVisible(False)
        for r in rows:
            rec = dict(r)
            rel_path = str(rec["rel_path"])
            full_path = join_rel_path(self._run_root, rel_path)
            q_sum = str(rec.get("quality_summary") or "").strip()
            # Keep technical metadata clean in keeper_reason when quality_summary renders in its own pill
            rec_for_reason = dict(rec)
            if q_sum:
                rec_for_reason["quality_summary"] = None
            card = _ComparisonAssetCard(
                file_id=int(rec["file_id"]),
                full_path=full_path,
                rel_path=rel_path,
                filename=str(rec["filename"]),
                size_bytes=int(rec["size_bytes"]),
                width=rec["width"],
                height=rec["height"],
                resolved_date=rec["resolved_datetime"],
                is_keeper=bool(int(rec["is_keeper"])),
                keeper_reason=explain_keeper_choice(rec_for_reason),
                quality_summary=q_sum,
                mode=self._mode,
            )
            card.keepClicked.connect(self._on_keep_override)
            self._cards_layout.addWidget(card)
            self._member_cards.append(card)

    def _sync_after_mutation(self) -> None:
        if self._run_id is None:
            return
        run = self._runs.get_run(self._run_id)
        if run:
            self.lbl_savings.setText(f"Reclaimable: {format_bytes(run.reclaimable_bytes)}")
            self.thresholdChangedAndReclustered.emit(self._run_id, run.similarity_threshold, run.reclaimable_bytes)
        if self._current_group_id is not None:
            self._populate_members(self._current_group_id)
        self.group_model.set_run(self._run_id, match_filter=self._active_filter)

    def _on_keep_override(self, file_id: int) -> None:
        if self._run_id is None or self._current_group_id is None:
            return
        self._dedup.set_group_keeper(self._run_id, self._current_group_id, file_id)
        self.lbl_how.setText("✓ Keeper override saved & learned in SQLite for future runs.")
        self._sync_after_mutation()

    def _on_keep_all(self) -> None:
        if self._run_id is None or self._current_group_id is None:
            return
        self._dedup.keep_all_in_group(self._run_id, self._current_group_id)
        self.lbl_how.setText("✓ Marked Keep Both / All — remembered in SQLite so this pair won't be flagged again.")
        self._sync_after_mutation()

    def _on_auto_select_best(self) -> None:
        if self._run_id is None:
            return
        self._dedup.auto_select_best_originals(self._run_id, group_id=None)
        self._sync_after_mutation()

    def _on_cloud_verify(self) -> None:
        if self._run_id is None or self._current_group_id is None:
            return
        ok, msg = self._dedup.verify_group_with_cloud_vision(self._run_id, self._current_group_id)
        if ok:
            self.lbl_match_badge.setText(msg)
            self.lbl_how.setText(f"Cloud Vision verdict: {msg}")
            self.group_model.set_run(self._run_id, match_filter=self._active_filter)
        else:
            QMessageBox.information(self, "Cloud Vision Escalation (Opt-In)", msg)
