"""Modal Liquid Glass Settings Sheet (keeps advanced technical knobs off the main canvas)."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPaintEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from mitodam._build_info import build_label
from mitodam.config import (
    APP_NAME,
    AppSettings,
    NonMediaPolicy,
    normalize_vision_model_tier,
    save_persisted_vision_model_tier,
)
from mitodam.ui.theme.tokens import ThemeMode, build_qss, get_palette, load_brand_icon
from mitodam.ui.widgets.liquid_glass import (
    LiquidGlassPill,
    MitoDAMLogoWidget,
    paint_liquid_glass_surface,
)


class SettingsDialog(QDialog):
    """Frameless translucent Liquid Glass modal settings & About sheet."""

    def __init__(self, settings: AppSettings, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._mode = mode
        self._palette = get_palette(mode)

        self.setWindowTitle(f"{APP_NAME} Settings")
        self.setWindowIcon(load_brand_icon())
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumWidth(520)
        self.setStyleSheet(build_qss(mode))

        root = QVBoxLayout(self)
        root.setContentsMargins(32, 26, 32, 26)
        root.setSpacing(15)

        # Unified MitoDAM Logo + About Header
        brand_row = QHBoxLayout()
        brand_row.setSpacing(14)
        brand_row.addWidget(MitoDAMLogoWidget(size=46))
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        hdr = QLabel(f"{APP_NAME} — Repair • Restore • Organize")
        hdr.setObjectName("PageTitle")
        sub = QLabel(f"{build_label()}  ·  Local-First Engine & Preferences")
        sub.setObjectName("MutedLabel")
        hdr_col.addWidget(hdr)
        hdr_col.addWidget(sub)
        brand_row.addLayout(hdr_col, 1)
        root.addLayout(brand_row)

        form = QFormLayout()
        form.setSpacing(12)

        self.spin_gap_hours = QDoubleSpinBox()
        self.spin_gap_hours.setRange(0.25, 72.0)
        self.spin_gap_hours.setSingleStep(0.5)
        self.spin_gap_hours.setSuffix(" h")
        self.spin_gap_hours.setValue(settings.temporal_gap_hours)
        form.addRow("Event Temporal Gap (hours):", self.spin_gap_hours)

        self.spin_gps_meters = QDoubleSpinBox()
        self.spin_gps_meters.setRange(10.0, 5000.0)
        self.spin_gps_meters.setSingleStep(25.0)
        self.spin_gps_meters.setDecimals(0)
        self.spin_gps_meters.setSuffix(" m")
        self.spin_gps_meters.setValue(min(5000.0, max(10.0, settings.resolved_gps_split_meters)))
        form.addRow("Event GPS Split Radius (meters):", self.spin_gps_meters)

        self.spin_neighbor_minutes = QDoubleSpinBox()
        self.spin_neighbor_minutes.setRange(1.0, 120.0)
        self.spin_neighbor_minutes.setSingleStep(5.0)
        self.spin_neighbor_minutes.setDecimals(0)
        self.spin_neighbor_minutes.setSuffix(" min")
        self.spin_neighbor_minutes.setValue(settings.visual_neighbor_window_minutes)
        form.addRow("Visual-Neighbor Timestamp Window:", self.spin_neighbor_minutes)

        self.chk_repair = QCheckBox("Repair missing timestamps from nearest visually matched reference (manual edit safe)")
        self.chk_repair.setChecked(settings.repair_missing_timestamps)
        form.addRow("Metadata Repair:", self.chk_repair)

        self.chk_xmp_portability = QCheckBox("Write open XMP sidecars & sync OS file dates for zero-lock-in portability")
        self.chk_xmp_portability.setChecked(settings.write_portable_xmp)
        form.addRow("Open XMP Portability:", self.chk_xmp_portability)

        self.chk_lock_sidecars = QCheckBox("Keep RAW + .xmp/.aae/.dop sidecar pairs locked together on move & rollback")
        self.chk_lock_sidecars.setChecked(settings.lock_raw_sidecars)
        form.addRow("RAW + Sidecar Lock:", self.chk_lock_sidecars)

        self.chk_exact_pixel = QCheckBox("Enable Tier 2 Exact Pixel Match (decoded RGB/RGBA across PNG/JPG/BMP/TIFF/WebP)")
        self.chk_exact_pixel.setChecked(settings.dedupe_exact_pixel)
        form.addRow("Dedupe Exact Pixel:", self.chk_exact_pixel)

        self.spin_dedupe_threshold = QDoubleSpinBox()
        self.spin_dedupe_threshold.setRange(70.0, 100.0)
        self.spin_dedupe_threshold.setSingleStep(1.0)
        self.spin_dedupe_threshold.setDecimals(0)
        self.spin_dedupe_threshold.setSuffix(" %")
        self.spin_dedupe_threshold.setValue(settings.resolved_dedupe_threshold_pct)
        form.addRow("Dedupe Visual Threshold:", self.spin_dedupe_threshold)

        self.chk_same_day_bias = QCheckBox("Same-Day Guardrail (require near-identical match across different capture days)")
        self.chk_same_day_bias.setChecked(settings.dedupe_same_day_bias)
        form.addRow("Dedupe Guardrail:", self.chk_same_day_bias)

        self.chk_event_sub = QCheckBox("Include Event subfolder inside Year\\Month (uncheck for pure YYYY\\MM_Month)")
        self.chk_event_sub.setChecked(settings.use_event_subfolders)
        form.addRow("Year → Month Layout:", self.chk_event_sub)

        self.combo_non_media = QComboBox()
        self.combo_non_media.addItem("Leave Non-Media In Place (Media-Only)", NonMediaPolicy.IN_PLACE)
        self.combo_non_media.addItem("Organize Non-Media into _Library/<Category>/<Year>", NonMediaPolicy.SORT_BY_CATEGORY)
        self.combo_non_media.setCurrentIndex(0 if settings.non_media_policy == NonMediaPolicy.IN_PLACE else 1)
        form.addRow("Non-Media Policy:", self.combo_non_media)

        self.chk_android_rename = QCheckBox(
            "Rename photos & videos into unified Android format (YYYYMMDD_HHMMSS_mmm.<ext>)"
        )
        self.chk_android_rename.setChecked(settings.rename_to_android_format)
        form.addRow("Filename Standardization:", self.chk_android_rename)

        self.chk_unknown_guardrail = QCheckBox(
            "Mark completely standalone undated files as 'Unknown / Not Possible' instead of guessing"
        )
        self.chk_unknown_guardrail.setChecked(settings.strict_unknown_standalone)
        form.addRow("Honest Unknown Guardrail:", self.chk_unknown_guardrail)

        self.chk_prescan_gate = QCheckBox(
            "Ask before scanning whether to recover old deleted data from the drive/device first"
        )
        self.chk_prescan_gate.setChecked(settings.ask_prescan_recovery_gate)
        form.addRow("Pre-Scan Recovery Gate:", self.chk_prescan_gate)

        self.edit_gemini_key = QLineEdit(settings.gemini_api_key)
        self.edit_gemini_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_gemini_key.setPlaceholderText("Optional — leave empty for 100% offline geo/rule naming")
        form.addRow("Gemini API Key (Opt-In):", self.edit_gemini_key)

        self.chk_cloud_vision = QCheckBox(
            "Enable opt-in Cloud Vision Escalation (verify borderline 70%–86% matches via Gemini)"
        )
        self.chk_cloud_vision.setChecked(settings.enable_cloud_vision_escalation)
        form.addRow("Cloud Vision:", self.chk_cloud_vision)

        root.addLayout(form)

        note = QLabel(
            "Local-First Privacy: By default MitoDAM runs 100% offline using its embedded GeoNames database. "
            "Supplying a Gemini API key opts in to sending only date & city metadata for richer event titles."
        )
        note.setWordWrap(True)
        note.setObjectName("MutedLabel")
        root.addWidget(note)

        btns = QHBoxLayout()
        btns.setSpacing(10)
        btns.addStretch()
        btn_cancel = LiquidGlassPill("Cancel", variant="glass", mode=mode, min_height=40)
        btn_cancel.clicked.connect(self.reject)
        btn_save = LiquidGlassPill("Save Changes", variant="primary", mode=mode, min_height=40)
        btn_save.clicked.connect(self._save_and_accept)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_save)
        root.addLayout(btns)

    def _save_and_accept(self) -> None:
        self._settings.temporal_gap_hours = float(self.spin_gap_hours.value())
        self._settings.gps_split_meters = float(self.spin_gps_meters.value())
        self._settings.gps_split_km = None
        self._settings.visual_neighbor_window_minutes = float(self.spin_neighbor_minutes.value())
        self._settings.repair_missing_timestamps = self.chk_repair.isChecked()
        self._settings.write_portable_xmp = self.chk_xmp_portability.isChecked()
        self._settings.sync_os_timestamps = self.chk_xmp_portability.isChecked()
        self._settings.lock_raw_sidecars = self.chk_lock_sidecars.isChecked()
        self._settings.dedupe_exact_pixel = self.chk_exact_pixel.isChecked()
        pct = float(self.spin_dedupe_threshold.value())
        self._settings.similarity_threshold = pct
        self._settings.dedupe_visual_threshold = round(pct / 100.0, 4)
        self._settings.dedupe_same_day_bias = self.chk_same_day_bias.isChecked()
        self._settings.use_event_subfolders = self.chk_event_sub.isChecked()
        self._settings.non_media_policy = self.combo_non_media.currentData()
        self._settings.rename_to_android_format = self.chk_android_rename.isChecked()
        self._settings.android_rename_include_ms = self.chk_android_rename.isChecked()
        self._settings.strict_unknown_standalone = self.chk_unknown_guardrail.isChecked()
        self._settings.ask_prescan_recovery_gate = self.chk_prescan_gate.isChecked()
        self._settings.gemini_api_key = self.edit_gemini_key.text().strip()
        self._settings.enable_cloud_vision_escalation = self.chk_cloud_vision.isChecked()
        self.accept()

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        card = QRectF(self.rect()).adjusted(10, 10, -10, -12)

        path = QPainterPath()
        path.addRoundedRect(card, 26.0, 26.0)
        bg = QLinearGradient(card.topLeft(), card.bottomRight())
        if self._palette.use_dark_dwm:
            bg.setColorAt(0.0, QColor(18, 26, 44, 236))
            bg.setColorAt(1.0, QColor(12, 16, 28, 244))
        else:
            bg.setColorAt(0.0, QColor(250, 252, 255, 242))
            bg.setColorAt(1.0, QColor(236, 242, 252, 246))
        p.fillPath(path, bg)

        paint_liquid_glass_surface(p, card, self._palette, radius=26.0, active=True, elevation=2)
        p.end()
