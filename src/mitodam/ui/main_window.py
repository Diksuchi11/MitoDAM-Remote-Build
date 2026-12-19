"""Main Application Shell: MitoDAM — Autonomous Digital Asset Manager (Drive-First & Zero-Lag).

Bottom Floating Dock:
  0. ⊞ Drives           (Drive-First starting point: C:\\, D:\\, external drives & custom folders)
  1. ◉ Browse & Gallery (Unified File Manager + Photos/Videos + 9 iPhone Collections & Utilities)
  2. ✦ Organize Things  (3rd Option — Full Autonomous Digital Asset Manager Engine Hub)
  3. ↺ History          (Transaction Journal & One-Click Rollback)
"""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from mitodam._build_info import build_label
from mitodam.config import APP_NAME, AppSettings, is_whole_drive_root, suggested_media_roots
from mitodam.core.drive_scanner import ScanResult
from mitodam.core.transaction_manager import ExecutionSummary, RollbackSummary, TransactionManager
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository
from mitodam.platform.win32_drives import DriveInfo
from mitodam.platform.win32_dwm import BackdropMode, apply_window_backdrop
from mitodam.ui.theme.tokens import (
    ThemeMode,
    build_qss,
    format_bytes,
    get_palette,
    load_brand_icon,
    make_display_font,
    parse_theme_mode,
)
from mitodam.ui.views.dashboard_view import DashboardView
from mitodam.ui.views.dedupe_view import DedupeStudioView
from mitodam.ui.views.drive_workspace_view import DriveWorkspaceView
from mitodam.ui.views.drives_home_view import DrivesHomeView
from mitodam.ui.views.dryrun_view import DryRunPreviewView
from mitodam.ui.views.folders_view import FoldersView
from mitodam.ui.views.gallery_view import GalleryView
from mitodam.ui.views.organize_hub_view import OrganizeHubView
from mitodam.ui.views.recovery_dialog import (
    PreScanRecoveryGateDialog,
    RecoverDeletedSetupDialog,
    RecoverDeletedSummaryDialog,
)
from mitodam.core.deleted_recovery import merge_recovered_with_scan_roots
from mitodam.ui.views.rollback_view import RollbackHistoryView
from mitodam.ui.views.settings_dialog import SettingsDialog
from mitodam.ui.widgets.async_loader import drain_async_pools, run_async
from mitodam.ui.widgets.liquid_glass import (
    AmbientGlassCanvas,
    FloatingNavDock,
    LiquidGlassPanel,
    LiquidGlassPill,
    MitoDAMLogoWidget,
    SegmentedGlassSwitcher,
    SmoothStackedWidget,
)
from mitodam.ui.widgets.stage_progress import StageProgressBanner
from mitodam.ui.widgets.touch_scroll import enable_touch_scrolling
from mitodam.workers.pipeline_runner import (
    AnalysisPipelineWorker,
    DedupeOnlyWorker,
    ExecutePlanWorker,
    OrganizeDryRunWorker,
    RecoverDeletedWorker,
    RollbackWorker,
    ScanWorker,
    SmartCollectionWorker,
)


class MitoDAMMainWindow(QMainWindow):
    """MitoDAM — Autonomous Digital Asset Manager shell with Drive-First UX & <100ms response."""

    def __init__(
        self,
        db: DatabaseManager,
        settings: AppSettings,
        *,
        preloaded_drives: list[DriveInfo] | None = None,
    ) -> None:
        super().__init__()
        self._db = db
        self._settings = settings
        self._runs = ScanRunRepository(db)
        raw_theme = str(getattr(settings, "theme_mode", "dark")).lower()
        self._theme_mode = parse_theme_mode(raw_theme or "dark")
        self._active_scope_categories: list[str] | None = None
        self._active_drive_root: str | None = None
        self._active_scan_targets: list[str] = []
        self._prescan_recovery_source_roots: list[str] = []
        self._drive_open_gen = 0

        self._scan_worker: ScanWorker | None = None
        self._dedupe_worker: DedupeOnlyWorker | None = None
        self._organize_worker: OrganizeDryRunWorker | None = None
        self._analysis_worker: AnalysisPipelineWorker | None = None
        self._smart_worker: SmartCollectionWorker | None = None
        self._exec_worker: ExecutePlanWorker | None = None
        self._rollback_worker: RollbackWorker | None = None
        self._recovery_worker: RecoverDeletedWorker | None = None
        self._scan_in_progress: bool = False
        self._dedupe_in_progress: bool = False
        self._pending_dedupe_categories: list[str] | None = None
        self._current_run_id: int | None = None

        build_lbl = build_label()
        self.setWindowTitle(f"{APP_NAME} — Repair • Restore • Organize")
        self.setWindowIcon(load_brand_icon())
        self.resize(1360, 880)
        self.setMinimumSize(1080, 720)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._canvas = AmbientGlassCanvas(mode=self._theme_mode)
        self.setCentralWidget(self._canvas)

        root_lay = QVBoxLayout(self._canvas)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        # ---- Top Spatial Header Bar ----
        top_bar = QWidget()
        top_lay = QHBoxLayout(top_bar)
        top_lay.setContentsMargins(28, 14, 28, 8)
        top_lay.setSpacing(12)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(11)
        self._brand_logo = MitoDAMLogoWidget(size=38)
        brand_text_col = QVBoxLayout()
        brand_text_col.setSpacing(0)
        lbl_brand = QLabel(f"{APP_NAME} — Repair • Restore • Organize")
        lbl_brand.setFont(make_display_font(13.5, QFont.Weight.Bold, letter_spacing_px=-0.3))
        lbl_arch = QLabel(build_lbl)
        lbl_arch.setObjectName("MutedLabel")
        brand_text_col.addWidget(lbl_brand)
        brand_text_col.addWidget(lbl_arch)
        brand_row.addWidget(self._brand_logo)
        brand_row.addLayout(brand_text_col)
        top_lay.addLayout(brand_row)

        top_lay.addStretch()

        # Live Activity Glass Pill
        self._activity_pill = LiquidGlassPanel(mode=self._theme_mode, radius=19.0, elevation=1)
        self._activity_pill.setFixedHeight(38)
        act_lay = QHBoxLayout(self._activity_pill)
        act_lay.setContentsMargins(16, 4, 16, 6)
        act_lay.setSpacing(10)
        self.lbl_activity = QLabel("Idle")
        self.lbl_activity.setStyleSheet("font-size: 12px; font-weight: 600;")
        self.bar_activity = QProgressBar()
        self.bar_activity.setFixedSize(96, 6)
        self.bar_activity.setTextVisible(False)
        self.bar_activity.setRange(0, 100)
        self.bar_activity.setVisible(False)
        act_lay.addWidget(self.lbl_activity)
        act_lay.addWidget(self.bar_activity)
        self._activity_pill.setVisible(False)
        top_lay.addWidget(self._activity_pill)

        # 3-Mode Segmented Glass Switcher (Liquid | Light | Dark)
        self.theme_switcher = SegmentedGlassSwitcher(initial_mode=self._theme_mode)
        self.theme_switcher.modeChanged.connect(self._set_theme_mode)
        top_lay.addWidget(self.theme_switcher)

        self.btn_settings = LiquidGlassPill("⚙  Settings", variant="glass", mode=self._theme_mode, min_height=38)
        self.btn_settings.clicked.connect(self._open_settings)
        top_lay.addWidget(self.btn_settings)

        root_lay.addWidget(top_bar)

        # ---- Interactive 0% -> 100% Foreground Stage Progress & 5-Stage Duplicate Lifecycle Banner ----
        self.stage_progress = StageProgressBanner(mode=self._theme_mode)
        self.stage_progress.cancelRequested.connect(self._cancel_active_operation)
        root_lay.addWidget(self.stage_progress)

        # ---- Main Stacked Views (Zero-Lag Switching) ----
        self.stack = SmoothStackedWidget()

        # 0: Drive-First Starting Point
        self.drives_home_view = DrivesHomeView(mode=self._theme_mode, preloaded_drives=preloaded_drives)

        # 1: Unified File Manager + Gallery Workspace (bound to chosen drive)
        self.folders_view = FoldersView(db, mode=self._theme_mode)
        self.gallery_view = GalleryView(db, mode=self._theme_mode)
        self.workspace_view = DriveWorkspaceView(
            self.folders_view,
            self.gallery_view,
            mode=self._theme_mode,
        )

        # 2: Organize Things Hub (3rd Dock Option — Scan & Scope, Smart Dedupe, Dry-Run, Rollback)
        self.dashboard_view = DashboardView(mode=self._theme_mode, preloaded_drives=preloaded_drives)
        self.dedupe_view = DedupeStudioView(db, mode=self._theme_mode, settings=settings)
        self.dryrun_view = DryRunPreviewView(db, mode=self._theme_mode)
        self._hub_rollback_view = RollbackHistoryView(db, mode=self._theme_mode)
        self.organize_hub = OrganizeHubView(
            self.dashboard_view,
            self.dedupe_view,
            self.dryrun_view,
            self._hub_rollback_view,
            mode=self._theme_mode,
        )

        # 3: Quick History & One-Click Rollback
        self.rollback_view = RollbackHistoryView(db, mode=self._theme_mode)

        self.stack.addWidget(self.drives_home_view)  # 0: Drives (Start Here)
        self.stack.addWidget(self.workspace_view)    # 1: Browse & Gallery (File Manager + Collections)
        self.stack.addWidget(self.organize_hub)      # 2: Organize Things (3rd Dock Option)
        self.stack.addWidget(self.rollback_view)     # 3: History
        root_lay.addWidget(self.stack, 1)

        # ---- Bottom Centered Floating Acrylic Pill Navigation Dock ----
        dock_wrap = QWidget()
        dock_lay = QHBoxLayout(dock_wrap)
        dock_lay.setContentsMargins(20, 4, 20, 14)
        dock_lay.addStretch()
        self.nav_dock = FloatingNavDock(mode=self._theme_mode)
        self.nav_dock.tabSelected.connect(self._switch_page)
        dock_lay.addWidget(self.nav_dock)
        dock_lay.addStretch()
        root_lay.addWidget(dock_wrap)

        # Wire Drive-First Navigation signals
        self.drives_home_view.driveSelected.connect(self._on_drive_selected)
        self.drives_home_view.foldersSelected.connect(self._on_folders_selected)
        self.drives_home_view.driveOpened.connect(self._on_drive_opened)
        self.drives_home_view.organizeDriveRequested.connect(self._on_organize_drive_requested)
        self.drives_home_view.organizeTargetsRequested.connect(self._on_organize_targets_requested)
        self.drives_home_view.recoverDeletedRequested.connect(self._start_recover_deleted_workflow)

        # Wire Browse & Gallery Workspace signals
        self.workspace_view.backToDrivesRequested.connect(lambda: self._switch_page(0))
        self.workspace_view.organizeRequested.connect(lambda: self._open_organize_things(0))
        self.gallery_view.smartScanRequested.connect(self._run_smart_collections_scan)
        self.gallery_view.openOrganizeRequested.connect(lambda: self._open_organize_things(0))
        self.folders_view.openOrganizeRequested.connect(lambda: self._open_organize_things(0))

        # Wire Organize Things (Consent-First Engine) signals
        self.dashboard_view.targetChanged.connect(self._on_dashboard_target_changed)
        self.dashboard_view.targetsChanged.connect(self._on_dashboard_targets_changed)
        self.dashboard_view.startScanRequested.connect(self._start_scan)
        self.dashboard_view.startMultiScanRequested.connect(self._start_multi_scan)
        self.dashboard_view.resumeScanRequested.connect(self._resume_scan)
        self.dashboard_view.pauseScanRequested.connect(self._pause_scan)
        self.dashboard_view.dedupeScopeRequested.connect(self._run_dedupe_on_scope)
        self.dashboard_view.organizeScopeRequested.connect(self._run_organize_on_scope)
        self.dashboard_view.recoverDeletedRequested.connect(self._start_recover_deleted_workflow)
        self.dashboard_view.runAnalysisRequested.connect(self._run_analysis)

        self.dedupe_view.thresholdChangedAndReclustered.connect(self._on_reclustered)
        self.dedupe_view.rebuildPlanRequested.connect(self._lock_counts_and_organize)

        self.dryrun_view.commitRequested.connect(self._commit_plan)
        self.rollback_view.rollbackRequested.connect(self._rollback_run)
        self._hub_rollback_view.rollbackRequested.connect(self._rollback_run)

        self._switch_page(0)
        self._apply_theme()

        # Touchscreen: kinetic finger-drag scrolling on every scroll area in
        # the app (Gallery, Folders, Dashboard, Drives, Dedupe, Rollback).
        # Views also enable it themselves so they work standalone.
        enable_touch_scrolling(self)

        # Background hydration: check resumable runs with ZERO UI thread block
        run_async(self._runs.get_latest_resumable_run, self._on_resumable_run_checked)

    def _on_resumable_run_checked(self, resumable) -> None:
        if resumable is not None:
            self.dashboard_view.set_resumable_run(resumable.run_id, resumable.root_path)

    def _on_dashboard_target_changed(self, root_path: str) -> None:
        self._active_drive_root = root_path
        self.workspace_view.set_active_drive_label(root_path)

    def _on_dashboard_targets_changed(self, paths: list[str]) -> None:
        self._active_scan_targets = list(paths)
        if paths:
            self._active_drive_root = paths[0]

    def _on_drive_selected(self, root_path: str, _drive_info) -> None:
        self._active_drive_root = root_path
        self._active_scan_targets = [root_path]
        self.dashboard_view.select_root_path(root_path)

    def _on_folders_selected(self, paths: list[str]) -> None:
        self._active_scan_targets = list(paths)
        if paths:
            self._active_drive_root = paths[0]
            self.dashboard_view.select_target_paths(paths)

    def _on_drive_opened(self, root_path: str, drive_info) -> None:
        """Open selected drive instantaneously in File Manager + Gallery and link latest SQLite index async."""
        self._active_drive_root = root_path
        self.dashboard_view.select_root_path(root_path)
        label = (
            f"{drive_info.drive_letter} {drive_info.label} · {drive_info.filesystem}"
            if drive_info is not None
            else root_path
        )
        self.workspace_view.set_active_drive_label(label)
        self.workspace_view.switch_mode(0)
        self.stack.setCurrentIndexSmooth(1)
        self.nav_dock.set_active_index(1)

        # Start live File Manager immediately (async os.scandir), and look up latest scan run in parallel
        self.folders_view.open_drive(root_path, run_id=None)
        self._drive_open_gen += 1
        gen = self._drive_open_gen
        norm_target = os.path.normcase(os.path.normpath(root_path))

        def _find_matching_run() -> int | None:
            runs = self._runs.list_runs(limit=30)
            for r in runs:
                if r.total_files_found > 0 and os.path.normcase(os.path.normpath(r.root_path)) == norm_target:
                    return r.run_id
            return None

        def _on_match(run_id: int | None) -> None:
            if gen != self._drive_open_gen:
                return
            self._current_run_id = run_id
            if run_id is not None:
                self.folders_view.load_run(run_id)
            self.gallery_view.open_drive(root_path, run_id=run_id)
            if run_id is not None:
                # Upgrade path: stale classifier tags recompute automatically.
                try:
                    from mitodam.core.gallery_classifier import GalleryClassifier as _GC
                    if _GC(self._db).needs_reclassification(run_id):
                        self._run_smart_collections_scan(run_id)
                except Exception:
                    pass

        run_async(_find_matching_run, _on_match)

    def _on_organize_drive_requested(self, root_path: str) -> None:
        self._active_drive_root = root_path
        self._active_scan_targets = [root_path]
        self.dashboard_view.select_root_path(root_path)
        self._open_organize_things(0)

    def _on_organize_targets_requested(self, paths: list[str]) -> None:
        if not paths:
            return
        self._active_scan_targets = list(paths)
        self._active_drive_root = paths[0]
        self.dashboard_view.select_target_paths(paths)
        self._open_organize_things(0)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_dwm_backdrop()

    def _apply_dwm_backdrop(self) -> None:
        pal = get_palette(self._theme_mode)
        apply_window_backdrop(
            int(self.winId()),
            dark_mode=pal.use_dark_dwm,
            backdrop=BackdropMode.ACRYLIC,
        )

    def _apply_theme(self) -> None:
        """Apply Acrylic Liquid Glass theme in-place (<30ms, zero DB or thumbnail reloads)."""
        self.setStyleSheet(build_qss(self._theme_mode))
        self._canvas.set_theme_mode(self._theme_mode)
        self.stage_progress.set_theme_mode(self._theme_mode)
        self._activity_pill.set_theme_mode(self._theme_mode)
        self.btn_settings.set_theme_mode(self._theme_mode)
        self.nav_dock.set_theme_mode(self._theme_mode)
        self.drives_home_view.set_theme_mode(self._theme_mode)
        self.workspace_view.set_theme_mode(self._theme_mode)
        self.gallery_view.set_theme_mode(self._theme_mode)
        self.folders_view.set_theme_mode(self._theme_mode)
        self.organize_hub.set_theme_mode(self._theme_mode)
        self.dashboard_view.set_theme_mode(self._theme_mode)
        self.dedupe_view.set_theme_mode(self._theme_mode)
        self.dryrun_view.set_theme_mode(self._theme_mode)
        self._hub_rollback_view.set_theme_mode(self._theme_mode)
        self.rollback_view.set_theme_mode(self._theme_mode)
        self._apply_dwm_backdrop()

    def _set_theme_mode(self, mode: ThemeMode) -> None:
        self._theme_mode = parse_theme_mode(mode)
        self._settings.theme_mode = self._theme_mode.value
        self._apply_theme()

    def _toggle_theme(self) -> None:
        order = (ThemeMode.LIQUID, ThemeMode.LIGHT, ThemeMode.DARK)
        nxt = order[(order.index(self._theme_mode) + 1) % len(order)]
        self.theme_switcher.set_mode(nxt, emit=True)

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self._settings, mode=self._theme_mode, parent=self)
        dlg.exec()

    def _switch_page(self, index: int) -> None:
        self.stack.setCurrentIndexSmooth(index)
        self.nav_dock.set_active_index(index)
        if index == 1 and self._active_drive_root:
            cur_dir = self.folders_view.current_directory
            if not cur_dir or (
                self._active_drive_root
                and os.path.isdir(self._active_drive_root)
                and os.path.normcase(os.path.normpath(self.folders_view._root_path or "")) != os.path.normcase(os.path.normpath(self._active_drive_root))
            ):
                self._on_drive_opened(self._active_drive_root, None)
        elif index == 3:
            self.rollback_view.refresh()

    def _open_organize_things(self, sub_index: int = 0) -> None:
        if self._active_scan_targets:
            self.dashboard_view.select_target_paths(self._active_scan_targets)
        elif self._active_drive_root:
            self.dashboard_view.select_root_path(self._active_drive_root)
        self._switch_page(2)
        self.organize_hub.switch_sub_page(sub_index)
        if sub_index == 3:
            self._hub_rollback_view.refresh()

    def _set_busy(self, message: str, current: int = 0, total: int = 0) -> None:
        self._activity_pill.setVisible(True)
        self.lbl_activity.setText(message)
        if total > 0:
            self.bar_activity.setVisible(True)
            self.bar_activity.setRange(0, total)
            self.bar_activity.setValue(min(current, total))
        else:
            self.bar_activity.setVisible(True)
            self.bar_activity.setRange(0, 0)

    def _clear_busy(self, status_text: str = "Idle") -> None:
        self.lbl_activity.setText(status_text)
        self.bar_activity.setVisible(False)
        self.bar_activity.setRange(0, 100)
        self.bar_activity.setValue(0)
        self._activity_pill.setVisible(bool(status_text and status_text != "Idle"))

    # ---- Gallery Smart Collections Indexing (NPU/GPU/CPU worker) ----
    def _run_smart_collections_scan(self, run_id: int) -> None:
        if self._smart_worker and self._smart_worker.isRunning():
            return
        self._set_busy("Classifying documents & collections…", 0, 100)
        self._smart_run_id = run_id
        self._smart_last_refresh = 0
        worker = SmartCollectionWorker(self._db, run_id)
        worker.progress.connect(self._on_smart_progress)
        worker.completed.connect(self._on_smart_collections_done)
        worker.failed.connect(self._on_worker_error)
        self._smart_worker = worker
        worker.start()

    def _on_smart_progress(self, current: int, total: int) -> None:
        # Live counts: geometry results flush every 100 files; reload
        # Gallery so Documents/Imports move in front of the user.
        self._set_busy("Classifying documents & collections…", current, max(1, total))
        if current - getattr(self, "_smart_last_refresh", 0) >= 100 or current >= total:
            self._smart_last_refresh = current
            rid = getattr(self, "_smart_run_id", None)
            if rid is not None:
                self.gallery_view.load_run(rid)

    def _on_smart_collections_done(self, run_id: int, counts: dict) -> None:
        self.gallery_view.load_run(run_id)
        self.folders_view.load_run(run_id)
        pending = getattr(self, "_pending_dedupe_after_smart", None)
        self._pending_dedupe_after_smart = None
        if pending is not None:
            self._run_dedupe_on_scope(run_id, pending, skip_confirm=True)
            return
        self._clear_busy(
            f"Smart Collections ready · {counts.get('QR_CODES', 0)} QR · {counts.get('PEOPLE', 0)} People · {counts.get('SCREENSHOTS', 0)} Screenshots"
        )

    # ---- Step 1: Inventory Scan ONLY (Full Drive or Strictly Scoped Folder(s)) ----
    def _start_scan(self, root_path: str) -> None:
        self._launch_scan_worker(root_path=root_path, scan_roots=[root_path], run_id=None)

    def _start_multi_scan(self, scan_roots: list[str]) -> None:
        if not scan_roots:
            return
        self._launch_scan_worker(root_path=scan_roots[0], scan_roots=scan_roots, run_id=None)

    def _resume_scan(self, run_id: int, root_path: str) -> None:
        self._launch_scan_worker(root_path=root_path, scan_roots=None, run_id=run_id)

    def _launch_scan_worker(
        self,
        *,
        root_path: str,
        scan_roots: list[str] | None,
        run_id: int | None,
    ) -> None:
        if self._scan_in_progress:
            # Never fail silently: the user must see WHY nothing happened.
            self._set_busy("A scan is already running — please wait for it to finish.")
            return
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._scan_worker.wait(500)
            if self._scan_worker.isRunning():
                self._set_busy("A scan is already running — please wait for it to finish.")
                return
        self._scan_in_progress = True
        self._active_drive_root = root_path
        if scan_roots:
            self._active_scan_targets = list(scan_roots)
        self.dashboard_view.set_scanning_state(True)
        if scan_roots and len(scan_roots) > 1:
            scan_lbl = f"Scanning {len(scan_roots)} selected folders"
        else:
            scan_lbl = f"Scanning {root_path}"
        self._set_busy(f"{scan_lbl}…", 4, 100)
        scan_detail = "Indexing Photos, Videos, Documents, Audio, Archives, Screenshots & Handwriting…"
        if is_whole_drive_root(root_path):
            # Whole-drive scans cover EVERYTHING, system folders included;
            # the classifier understands those files (no photos/passports
            # are invented from LICENSE/code files). Say so up front: it
            # takes longer, and Organize will never move system files.
            media = ", ".join(p.name for p in suggested_media_roots()) or "Pictures, Documents, Downloads, Desktop"
            scan_detail += (
                " Whole-drive scan: everything is scanned, including system & "
                "code folders (Windows, Program Files, AppData, site-packages, "
                ".venv, node_modules, .git…) — MitoDAM recognises there are no "
                "photos or documents to invent there, so this takes longer. "
                "Organize will never move system files. "
                f"For a faster scan, choose {media} instead."
            )
        self.stage_progress.start_operation(
            f"Inventory Scan — {scan_lbl}",
            scan_detail,
            dedupe_visual_track=False,
            initial_percent=4.0,
        )
        worker = ScanWorker(
            self._db,
            self._settings,
            root_path,
            scan_roots=scan_roots,
            run_id=run_id,
        )
        worker.progress.connect(self._on_scan_progress)
        worker.completed.connect(self._on_scan_completed)
        worker.failed.connect(self._on_worker_error)
        self._scan_worker = worker
        worker.start()

    def _on_scan_progress(self, p) -> None:
        self.dashboard_view.update_scan_progress(p)
        tot_dirs = max(1, int(p.dirs_completed) + int(p.dirs_pending))
        pct = min(96.0, max(6.0, (float(p.dirs_completed) / float(tot_dirs)) * 95.0))
        self.stage_progress.update_progress(
            pct,
            detail=f"{p.files_indexed:,} files indexed ({format_bytes(p.bytes_indexed)}) · {p.files_per_sec:,.0f} files/s",
        )

    def _pause_scan(self) -> None:
        if self._scan_worker and self._scan_worker.isRunning():
            self.lbl_activity.setText("Pausing cleanly at checkpoint…")
            self._scan_worker.request_pause()
        elif self._dedupe_worker and self._dedupe_worker.isRunning():
            self.lbl_activity.setText("Pausing cleanly at checkpoint…")
            self._dedupe_worker.request_pause()

    def _on_scan_completed(self, res: ScanResult) -> None:
        self._scan_in_progress = False
        self._current_run_id = res.run_id
        self.dashboard_view.update_scan_result(res)
        self.gallery_view.load_run(res.run_id)
        self.folders_view.load_run(res.run_id)
        self.rollback_view.refresh()
        self._hub_rollback_view.refresh()

        pending_cats = self._pending_dedupe_categories
        self._pending_dedupe_categories = None
        self._pending_dedupe_after_smart = pending_cats

        hw_cnt = res.category_counts.get("HANDWRITING", 0)
        ss_cnt = res.category_counts.get("SCREENSHOT", 0)

        if res.status == "CANCELLED":
            self.stage_progress.cancel_operation(
                "Inventory Scan Cancelled",
                f"Stopped cleanly after {res.files_indexed:,} files — no files were moved or modified.",
            )
            self._clear_busy(f"Scan cancelled ({res.files_indexed:,} files indexed)")
            return

        if res.files_indexed == 0:
            self.stage_progress.finish_operation(
                "Inventory Scan Finished (100%)",
                "0 files found in the selected target.",
            )
            self._clear_busy("Inventory scan finished · 0 files found")
            return

        self.stage_progress.finish_operation(
            "Inventory Ready (100%)",
            f"{res.files_indexed:,} files ({format_bytes(res.bytes_indexed)}) · "
            f"{res.category_counts.get('PHOTO', 0):,} Photos · {res.category_counts.get('VIDEO', 0):,} Videos · "
            f"{ss_cnt:,} Screenshots · {hw_cnt:,} Handwriting — Click Find Duplicates to continue.",
        )
        self._clear_busy(f"Inventory ready · {res.files_indexed:,} files ({format_bytes(res.bytes_indexed)})")
        # Classification runs AUTOMATICALLY after every scan (v0.3.4 fix:
        # previously only the manual 'Scan Smart Tags' button triggered it,
        # so Gallery counts stayed at scan-time categories forever).
        if res.status == "SCANNED" and res.files_indexed > 0:
            self._run_smart_collections_scan(res.run_id)

    # ---- Step 2: Confirmation-Gated Visual-Intelligence Duplicate Scan (Pure Visual 0% -> 100% Progression) ----
    def _confirm_find_duplicates(self, target_summary: str, categories: list[str]) -> bool:
        """Show a clear confirmation dialog before starting duplicate detection."""
        thresh_pct = int(round(self._settings.resolved_dedupe_threshold_pct))
        cat_preview = "All Categories" if len(categories) >= 9 else ", ".join(c.title() for c in categories)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Find Duplicates")
        box.setText("Are you sure you want to run duplicate detection on this scope?")
        box.setInformativeText(
            f"Target: {target_summary}\n"
            f"Categories: {cat_preview}\n"
            f"Precision: 100% Exact Byte/Pixel + {thresh_pct}% Near-Duplicate / Burst (visual matching; filenames ignored)\n\n"
            "No files will be moved or deleted during duplicate detection."
        )
        btn_yes = box.addButton("Yes, Find Duplicates", QMessageBox.ButtonRole.AcceptRole)
        btn_cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_yes)
        box.exec()
        return box.clickedButton() == btn_yes and btn_cancel is not None

    def _run_dedupe_on_scope(self, run_id: int, categories: list[str], *, skip_confirm: bool = False) -> None:
        if self._dedupe_in_progress or self._scan_in_progress:
            # Never fail silently: the user must see WHY nothing happened.
            # (Previously this returned with no message at all, so "Find
            # Duplicates" looked dead after an inventory scan.)
            self._set_busy(
                "Still finishing the previous operation — please wait a moment, then tap Find Duplicates again."
            )
            return
        if self._dedupe_worker is not None and self._dedupe_worker.isRunning():
            self._dedupe_worker.wait(500)
            if self._dedupe_worker.isRunning():
                self._set_busy(
                    "Still finishing the previous operation — please wait a moment, then tap Find Duplicates again."
                )
                return

        roots = self.dashboard_view.selected_scan_roots()
        if not roots and self._active_scan_targets:
            roots = list(self._active_scan_targets)
        elif not roots and self._active_drive_root:
            roots = [self._active_drive_root]

        if not skip_confirm:
            target_label = (
                roots[0]
                if len(roots) == 1
                else (f"{len(roots)} selected folders" if roots else "Current target")
            )
            if not self._confirm_find_duplicates(target_label, categories):
                return

        # If target hasn't been scanned yet, seamlessly scan it first and chain straight into deduplication!
        if not run_id or run_id <= 0:
            if not roots:
                QMessageBox.information(
                    self,
                    "Select a Drive or Folder",
                    "Please select a drive or add at least one folder before running Find Duplicates.",
                )
                return
            self._pending_dedupe_categories = list(categories)
            self._launch_scan_worker(root_path=roots[0], scan_roots=roots, run_id=None)
            return

        self._dedupe_in_progress = True
        self._active_scope_categories = list(categories)
        self.dashboard_view.set_deduping_state(True)
        self._set_busy(f"Finding duplicates ({len(categories)} categories)…", 2, 100)
        self.stage_progress.start_operation(
            "Finding Duplicates",
            "Checking file sizes & exact byte signatures…",
            dedupe_visual_track=True,
            initial_percent=2.0,
        )
        worker = DedupeOnlyWorker(self._db, self._settings, run_id, categories=categories)
        worker.statusChanged.connect(self._on_dedupe_status)
        worker.dedupProgress.connect(self._on_dedupe_visual_progress)
        worker.completed.connect(self._on_dedupe_only_completed)
        worker.cancelled.connect(self._on_dedupe_cancelled)
        worker.paused.connect(self._on_dedupe_paused)
        worker.failed.connect(self._on_worker_error)
        self._dedupe_worker = worker
        worker.start()

    def _on_dedupe_paused(self) -> None:
        self._dedupe_in_progress = False
        self.dashboard_view.set_deduping_state(False)
        self.stage_progress.cancel_operation(
            "Duplicate Scan Paused",
            "Paused cleanly at a checkpoint — progress is saved. "
            "Run Find Duplicates again to resume where it stopped. "
            "No files were moved or modified.",
        )
        self._clear_busy("Duplicate scan paused — resume with Find Duplicates")

    def _on_dedupe_cancelled(self) -> None:
        self._dedupe_in_progress = False
        self.dashboard_view.set_deduping_state(False)
        self.stage_progress.cancel_operation(
            "Duplicate Scan Cancelled",
            "Stopped cleanly — no files were moved or modified.",
        )
        self._clear_busy("Duplicate scan cancelled")

    def _cancel_active_operation(self) -> None:
        """Gracefully cancel whichever foreground background pipeline worker is currently running."""
        cancelled_any = False
        if self._dedupe_worker is not None and self._dedupe_worker.isRunning():
            self._dedupe_worker.request_cancel()
            cancelled_any = True
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._scan_worker.request_cancel()
            cancelled_any = True
        if self._organize_worker is not None and self._organize_worker.isRunning():
            self._organize_worker.request_cancel()
            cancelled_any = True
        if self._analysis_worker is not None and self._analysis_worker.isRunning():
            self._analysis_worker.request_cancel()
            cancelled_any = True
        if self._exec_worker is not None and self._exec_worker.isRunning():
            self._exec_worker.request_cancel()
            cancelled_any = True
        if self._recovery_worker is not None and self._recovery_worker.isRunning():
            self._recovery_worker.request_cancel()
            cancelled_any = True
        if cancelled_any:
            self._set_busy("Stopping cleanly at next checkpoint…")
        else:
            self.stage_progress.hide_banner()

    def _on_dedupe_status(self, message: str, current: int, total: int) -> None:
        self._set_busy(message, current, total)
        pct = (100.0 * current / max(1, total)) if total > 0 else 0.0
        self.stage_progress.update_progress(pct, detail=message)

    def _on_dedupe_visual_progress(self, p) -> None:
        pct = float(getattr(p, "percent", 0))
        stage_idx = int(getattr(p, "stage_index", 0))
        title = str(getattr(p, "stage_title", "")) or f"Analyzing duplicates ({int(pct)}%)…"
        self.stage_progress.update_progress(pct, detail=title, stage_index=stage_idx)

    def _on_dedupe_only_completed(self, dedup) -> None:
        self._dedupe_in_progress = False
        self._current_run_id = dedup.run_id
        self.dashboard_view.set_deduping_state(False)
        self.dashboard_view.update_reclaimable_bytes(dedup.total_reclaimable_bytes)
        self.dedupe_view.load_run(dedup.run_id, scope_categories=self._active_scope_categories)
        self.gallery_view.load_run(dedup.run_id)
        self.folders_view.load_run(dedup.run_id)
        total_clusters = dedup.exact_group_count + dedup.visual_group_count
        self.stage_progress.finish_operation(
            "Duplicate Scan Finished (100%)",
            f"{total_clusters:,} duplicate clusters found "
            f"({dedup.exact_group_count:,} Exact · {dedup.visual_group_count:,} Visual · "
            f"{format_bytes(dedup.total_reclaimable_bytes)} reclaimable) — Review & choose keepers below.",
        )
        self._clear_busy(
            f"Dedupe ready · {total_clusters:,} clusters "
            f"({format_bytes(dedup.total_reclaimable_bytes)} reclaimable)"
        )
        self._open_organize_things(1)

    def _lock_counts_and_organize(self, run_id: int) -> None:
        """Step 4: Lock final duplicate decisions -> Majority EXIF Repair -> YYYYMMDD_HHMMSS Rename -> Year & Events Preview."""
        cats = self._active_scope_categories or self.dashboard_view.selected_categories()
        self._run_organize_on_scope(run_id, cats)

    # ---- Step 4: Final Count Lock -> Majority EXIF Repair -> Rename (YYYYMMDD_HHMMSS) -> Year & Events Dry-Run ----
    def _run_organize_on_scope(self, run_id: int, categories: list[str]) -> None:
        if self._organize_worker and self._organize_worker.isRunning():
            return
        self._active_scope_categories = list(categories)
        self._set_busy(f"Repairing EXIF & building Year/Events Dry-Run ({len(categories)} categories)…", 5, 100)
        self.stage_progress.start_operation(
            "EXIF Repair, Android Renaming & Year/Events Sorting",
            "Inspecting majority EXIF clusters, repairing missing/outlier dates & preparing YYYYMMDD_HHMMSS names…",
            dedupe_visual_track=False,
            initial_percent=6.0,
        )
        worker = OrganizeDryRunWorker(self._db, self._settings, run_id, categories=categories)
        worker.statusChanged.connect(self._on_step_progress)
        worker.completed.connect(self._on_organize_completed)
        worker.cancelled.connect(self._on_organize_cancelled)
        worker.failed.connect(self._on_worker_error)
        self._organize_worker = worker
        worker.start()

    def _on_organize_cancelled(self) -> None:
        self.stage_progress.cancel_operation(
            "EXIF Repair & Dry-Run Cancelled",
            "Stopped cleanly — no files were renamed or moved.",
        )
        self._clear_busy("Organize preview cancelled")

    def _on_step_progress(self, message: str, current: int, total: int) -> None:
        self._set_busy(message, current, total)
        pct = (100.0 * current / max(1, total)) if total > 0 else 0.0
        self.stage_progress.update_progress(pct, detail=message)

    def _on_organize_completed(self, summaries: dict) -> None:
        dry_run = summaries["dry_run"]
        meta_res = summaries.get("metadata")
        self._current_run_id = dry_run.run_id
        self.dryrun_view.load_run(dry_run.run_id, summary=dry_run, metadata_summary=meta_res)
        self.gallery_view.load_run(dry_run.run_id)
        self.folders_view.load_run(dry_run.run_id)
        rep_tot = (
            int(getattr(meta_res, "repaired_majority", 0))
            + int(getattr(meta_res, "repaired_visual", 0))
            + int(getattr(meta_res, "repaired_folder", 0))
            if meta_res is not None
            else 0
        )
        self.stage_progress.finish_operation(
            "Step 4 Complete · Zero-Mutation Dry-Run Preview Ready (100%)",
            f"{dry_run.move_rename_count:,} files staged as YYYYMMDD_HHMMSS into Year/Events · "
            f"{dry_run.quarantine_count:,} duplicates staged for Safe Quarantine · {rep_tot:,} dates repaired.",
        )
        self._clear_busy(f"Dry-Run ready · {dry_run.move_rename_count:,} moves, {dry_run.quarantine_count:,} quarantined")
        self._open_organize_things(2)

    def _run_analysis(self, run_id: int) -> None:
        if self._analysis_worker and self._analysis_worker.isRunning():
            return
        self._set_busy("Analyzing duplicates & organizing events…")
        worker = AnalysisPipelineWorker(
            self._db, self._settings, run_id, categories=self._active_scope_categories
        )
        worker.statusChanged.connect(self._set_busy)
        worker.completed.connect(self._on_analysis_completed)
        worker.failed.connect(self._on_worker_error)
        self._analysis_worker = worker
        worker.start()

    def _on_analysis_completed(self, summaries: dict) -> None:
        dedup = summaries["dedup"]
        dry_run = summaries["dry_run"]
        self._current_run_id = dedup.run_id
        self.dashboard_view.update_reclaimable_bytes(dedup.total_reclaimable_bytes)
        self.dedupe_view.load_run(dedup.run_id, scope_categories=self._active_scope_categories)
        self.dryrun_view.load_run(dry_run.run_id, summary=dry_run)
        self.gallery_view.load_run(dedup.run_id)
        self.folders_view.load_run(dedup.run_id)
        self._clear_busy(f"Ready · {format_bytes(dedup.total_reclaimable_bytes)} reclaimable")
        self._open_organize_things(1 if (dedup.exact_group_count + dedup.visual_group_count) > 0 else 2)

    def _on_reclustered(self, run_id: int, _threshold: float, total_reclaimable: int) -> None:
        self.dashboard_view.update_reclaimable_bytes(total_reclaimable)
        self._clear_busy(f"Run #{run_id} · {format_bytes(total_reclaimable)} reclaimable")

    def _rebuild_dry_run_only(self, run_id: int) -> None:
        self._set_busy("Rebuilding Dry-Run plan…")

        def _worker():
            return TransactionManager(self._db, self._settings).build_dry_run_plan(
                run_id,
                categories=self._active_scope_categories,
            )

        def _done(dry_res) -> None:
            self.dryrun_view.load_run(run_id, summary=dry_res)
            self._clear_busy(f"Dry-Run updated · {dry_res.move_rename_count:,} moves")
            self._open_organize_things(2)

        run_async(_worker, _done, self._on_worker_error)

    # ---- Atomic Commit ----
    def _commit_plan(self, run_id: int) -> None:
        if self._exec_worker and self._exec_worker.isRunning():
            return
        self._set_busy(f"Restructuring Run #{run_id}…", 0, 100)
        self.stage_progress.start_operation(
            f"Applying Atomic Restructuring · Run #{run_id}",
            "Moving kept files to Year/Events & quarantining duplicates safely…",
            dedupe_visual_track=False,
            initial_percent=2.0,
        )
        worker = ExecutePlanWorker(self._db, self._settings, run_id)
        worker.progress.connect(
            lambda cur, tot, name: self._on_step_progress(f"Moving {name}…", cur, max(1, tot))
        )
        worker.completed.connect(self._on_commit_completed)
        worker.failed.connect(self._on_worker_error)
        self._exec_worker = worker
        worker.start()

    def _on_commit_completed(self, res: ExecutionSummary) -> None:
        self.stage_progress.finish_operation(
            f"Restructuring Complete · Run #{res.run_id} (100%)",
            f"{res.committed_count:,} files moved / safely quarantined ({format_bytes(res.bytes_quarantined)} reclaimed) · One-Click Rollback ready.",
        )
        self._clear_busy(f"Completed Run #{res.run_id} ({res.committed_count:,} files)")
        self.rollback_view.refresh()
        self._hub_rollback_view.refresh()
        QMessageBox.information(
            self,
            "Drive Restructuring Complete",
            f"Run #{res.run_id} completed ({res.status}).\n\n"
            f"• Files moved / quarantined: {res.committed_count:,}\n"
            f"• Failed: {res.failed_count:,}\n"
            f"• Quarantined space: {format_bytes(res.bytes_quarantined)}\n\n"
            "You can restore the entire drive anytime from Rollback History.",
        )
        self._open_organize_things(3)

    # ---- Optional Pre-Scan Workflow: Safe Read-Only Deleted File Recovery ----
    def _start_recover_deleted_workflow(self, source_target: str) -> None:
        if self._recovery_worker is not None and self._recovery_worker.isRunning():
            return
        if not source_target or not os.path.exists(source_target):
            QMessageBox.information(
                self,
                "Select a Drive or Folder",
                "Please select an existing drive or folder before starting deleted file recovery.",
            )
            return

        dlg = RecoverDeletedSetupDialog(source_target, mode=self._theme_mode, parent=self)
        if dlg.exec() != RecoverDeletedSetupDialog.DialogCode.Accepted:
            return
        out_dir = dlg.selected_output_dir
        if not out_dir:
            return
        self.launch_recovery_worker(
            source_target,
            out_dir,
            enable_raw_carving=dlg.enable_raw_carving,
            raw_scan_limit_mb=dlg.raw_scan_limit_mb,
            time_box_minutes=dlg.time_box_minutes,
        )

    def launch_recovery_worker(
        self,
        source_target: str,
        output_dir: str,
        *,
        enable_raw_carving: bool = False,
        raw_scan_limit_mb: int = 128,
        raw_image_path: str | None = None,
        time_box_minutes: float | None = 60,
    ) -> None:
        """Start read-only deleted file recovery on a background QThread with single-bar progress."""
        if self._recovery_worker is not None and self._recovery_worker.isRunning():
            return
        self._set_busy(f"Recovering deleted files from {source_target}…", 4, 100)
        self.stage_progress.start_operation(
            f"Recovering Deleted Files (Read-Only) — {source_target}",
            f"Writing safely to {output_dir}…",
            dedupe_visual_track=False,
            initial_percent=4.0,
        )
        worker = RecoverDeletedWorker(
            source_target,
            output_dir,
            enable_raw_carving=enable_raw_carving,
            raw_scan_limit_mb=raw_scan_limit_mb,
            raw_image_path=raw_image_path,
            time_box_minutes=time_box_minutes,
        )
        worker.progress.connect(
            lambda cur, tot, msg: self._on_step_progress(msg, cur, max(1, tot))
        )
        worker.completed.connect(self._on_recovery_completed)
        worker.cancelled.connect(self._on_recovery_cancelled)
        worker.failed.connect(self._on_worker_error)
        self._recovery_worker = worker
        worker.start()

    def _on_recovery_cancelled(self) -> None:
        self.stage_progress.cancel_operation(
            "Deleted File Recovery Cancelled",
            "Stopped safely — original drive sectors were never modified.",
        )
        self._clear_busy("Recovery cancelled")

    def _on_recovery_completed(self, summary) -> None:
        self.stage_progress.finish_operation(
            f"Recovery Finished · {summary.total_recovered_files:,} Files Recovered (100%)",
            f"Saved safely ({format_bytes(summary.total_recovered_bytes)}) into {summary.output_dir}",
        )
        self._clear_busy(
            f"Recovered {summary.total_recovered_files:,} files ({format_bytes(summary.total_recovered_bytes)})"
        )
        res_dlg = RecoverDeletedSummaryDialog(summary, mode=self._theme_mode, parent=self)
        if res_dlg.exec() == RecoverDeletedSummaryDialog.DialogCode.Accepted and res_dlg.scan_and_dedupe_requested:
            self._handoff_recovered_folder_to_scan_and_dedupe(summary.output_dir)

    def prompt_prescan_recovery_gate(self, source_roots: list[str]) -> bool:
        """Ask the user before scanning whether to recover old deleted data first.

        Returns True if recovery was launched (pausing normal scan until recovery completes
        and merges its staged folder with `source_roots`), False to proceed directly to scan.
        """
        if not source_roots or not self._settings.ask_prescan_recovery_gate:
            return False
        primary = source_roots[0]
        if not os.path.exists(primary):
            return False
        gate = PreScanRecoveryGateDialog(primary, mode=self._theme_mode, parent=self)
        if gate.exec() == PreScanRecoveryGateDialog.DialogCode.Accepted and gate.recover_first:
            self._prescan_recovery_source_roots = list(source_roots)
            self._start_recover_deleted_workflow(primary)
            return True
        return False

    def prompt_android_filename_standardization(self) -> bool:
        """Ask the user whether to rename photos & videos into unified Android format YYYYMMDD_HHMMSS_mmm.<ext>."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Unified Android-Style Filename Standardization")
        box.setText("Do you want to rename photos and videos into unified Android format?")
        box.setInformativeText(
            "Format: YYYYMMDD_HHMMSS_mmm.<ext> (Year, Month, Date, Hour, Minute, Second, Milliseconds)\n\n"
            "• Files without milliseconds default safely to _000 with collision-free suffixes.\n"
            "• Standalone files with unknown dates keep safe UNKNOWN_DATE_<name> fallbacks.\n"
            "• Choose 'Keep Original Filenames' to organize into Year / Month / Event folders without renaming."
        )
        btn_yes = box.addButton("Yes — Rename to YYYYMMDD_HHMMSS_mmm", QMessageBox.ButtonRole.AcceptRole)
        btn_keep = box.addButton("Keep Original Filenames", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_yes)
        box.exec()
        chosen = box.clickedButton() == btn_yes and btn_keep is not None
        self._settings.rename_to_android_format = chosen
        self._settings.android_rename_include_ms = chosen
        return chosen

    def _handoff_recovered_folder_to_scan_and_dedupe(self, recovered_dir: str) -> None:
        """Merge the staged recovery folder with the normal dataset (when initiated from Pre-Scan Gate) and launch Scan → Dedupe."""
        if not recovered_dir or not os.path.isdir(recovered_dir):
            return
        merged_roots = merge_recovered_with_scan_roots(
            self._prescan_recovery_source_roots,
            recovered_dir,
        )
        self._prescan_recovery_source_roots = []
        self._active_scan_targets = list(merged_roots)
        self._active_drive_root = merged_roots[0]
        self.dashboard_view.select_target_paths(merged_roots)
        self._open_organize_things(0)
        self._pending_dedupe_categories = self.dashboard_view.selected_categories()
        self._launch_scan_worker(root_path=merged_roots[0], scan_roots=merged_roots, run_id=None)

    # ---- One-Click Rollback ----
    def _rollback_run(self, run_id: int) -> None:
        if self._rollback_worker and self._rollback_worker.isRunning():
            return
        self._set_busy(f"Rolling back Run #{run_id}…", 0, 100)
        self.stage_progress.start_operation(
            f"One-Click Rollback · Restoring Run #{run_id}",
            "Replaying transaction journal in reverse sequence…",
            dedupe_visual_track=False,
            initial_percent=2.0,
        )
        worker = RollbackWorker(self._db, self._settings, run_id)
        worker.progress.connect(
            lambda cur, tot, name: self._on_step_progress(f"Restoring {name}…", cur, max(1, tot))
        )
        worker.completed.connect(self._on_rollback_completed)
        worker.failed.connect(self._on_worker_error)
        self._rollback_worker = worker
        worker.start()

    def _on_rollback_completed(self, res: RollbackSummary) -> None:
        self.stage_progress.finish_operation(
            f"Rollback Complete · Run #{res.run_id} (100%)",
            f"{res.restored_count:,} files restored byte-for-byte · {res.dirs_pruned:,} empty folders pruned.",
        )
        self._clear_busy(f"Rolled Back Run #{res.run_id} ({res.restored_count:,} restored)")
        self.rollback_view.refresh()
        self._hub_rollback_view.refresh()
        QMessageBox.information(
            self,
            "Rollback Complete",
            f"Run #{res.run_id} successfully restored.\n\n"
            f"• Files restored to original paths: {res.restored_count:,}\n"
            f"• Empty folders pruned: {res.dirs_pruned:,}\n"
            f"• Failures: {res.failed_count:,}",
        )

    def _on_worker_error(self, tb: str) -> None:
        self._scan_in_progress = False
        self._dedupe_in_progress = False
        self._pending_dedupe_categories = None
        self.dashboard_view.set_scanning_state(False)
        self.dashboard_view.set_deduping_state(False)
        self.stage_progress.hide_banner()
        self._clear_busy("Operation failed")
        QMessageBox.critical(self, "MitoDAM Pipeline Error", tb[-2000:])

    def closeEvent(self, event) -> None:
        for w in (
            self._scan_worker,
            self._dedupe_worker,
            self._organize_worker,
            self._analysis_worker,
            self._smart_worker,
            self._exec_worker,
            self._recovery_worker,
        ):
            if w is not None and w.isRunning():
                if hasattr(w, "request_cancel"):
                    w.request_cancel()
                w.wait(3000)
        drain_async_pools(3000)
        self._db.close_all()
        super().closeEvent(event)
