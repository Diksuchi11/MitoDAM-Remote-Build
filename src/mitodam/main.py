"""MitoDAM entry point — Repair • Restore • Organize. Logo-loop intro splash."""

from __future__ import annotations

import ctypes
import logging
import sys
import time
from logging.handlers import RotatingFileHandler

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QApplication

from mitodam.config import (
    APP_NAME,
    APP_VERSION,
    AppSettings,
    default_app_data_dir,
    load_persisted_vision_model_tier,
)
from mitodam.db.connection import DatabaseManager
from mitodam.platform.win32_drives import discover_drives
from mitodam.ui.splash_screen import LiquidGlassSplashScreen
from mitodam.ui.theme.tokens import ThemeMode, load_brand_icon, register_app_fonts


def _set_windows_app_id() -> None:
    """Bind Windows Taskbar & Alt+Tab identity so MitoDAM's custom .ico always displays."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MitoDAM.Desktop.App.1")
    except Exception:
        pass


def _configure_logging() -> None:
    log_dir = default_app_data_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        log_dir / "mitodam.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[handler],
    )


class _AsyncBootstrapWorker(QThread):
    """Initializes SQLite WAL + native Win32 drive discovery off the UI thread during splash."""

    ready = Signal(object, object, list)  # db, settings, drives
    progress = Signal(float, str)  # staged intro progress (real work)

    def run(self) -> None:
        self.progress.emit(0.42, "Loading settings…")
        settings = AppSettings(vision_model_tier=load_persisted_vision_model_tier())
        self.progress.emit(0.58, "Opening library database…")
        db = DatabaseManager(settings.db_path)
        db.initialize()
        self.progress.emit(0.76, "Discovering drives…")
        drives = discover_drives()
        self.ready.emit(db, settings, drives)


def main() -> int:
    t_start = time.perf_counter()
    _set_windows_app_id()
    _configure_logging()

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyle("Fusion")

    # 1. Register bundled Inter typography & unified MitoDAM Liquid-Glass Monolith icon
    register_app_fonts(app)
    brand_icon = load_brand_icon()
    if not brand_icon.isNull():
        app.setWindowIcon(brand_icon)

    # 2. Pop up frameless Liquid Glass Splash immediately (<100 ms)
    splash = LiquidGlassSplashScreen(mode=ThemeMode.LIQUID)
    if not brand_icon.isNull():
        splash.setWindowIcon(brand_icon)
    screen = app.primaryScreen()
    if screen is not None:
        geo = screen.availableGeometry()
        splash.move(
            geo.center().x() - splash.width() // 2,
            geo.center().y() - splash.height() // 2,
        )
    splash.set_progress(0.18, "Preparing workspace…")
    splash.start_intro()
    splash.set_progress(0.32, "Preparing workspace…")
    app.processEvents()

    # 3. Run SQLite WAL + drive discovery asynchronously while splash sweeps (~750 ms total)
    holder: dict[str, object] = {}
    bootstrap = _AsyncBootstrapWorker()
    holder["bootstrap"] = bootstrap

    def _on_bootstrap_ready(db: DatabaseManager, settings: AppSettings, drives: list) -> None:
        # Lazy-import MainWindow only after splash is visible for <100ms time-to-first-frame
        splash.set_progress(0.88, "Building interface…")
        app.processEvents()
        from mitodam.ui.main_window import MitoDAMMainWindow

        window = MitoDAMMainWindow(db, settings, preloaded_drives=drives)
        holder["window"] = window
        # Show the real interface beneath the splash, then zoom through
        # the logo's central O to reveal it (user concept, 15 Dec 2026).
        window.show()
        splash.cover(window.geometry())
        splash.finished.connect(window.raise_)
        splash.finished.connect(window.activateWindow)
        splash.mark_ready()

    bootstrap.progress.connect(splash.set_progress)
    bootstrap.ready.connect(_on_bootstrap_ready)
    bootstrap.start()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
