# MitoDAM v2 — Architecture, Merge Provenance & Validation Status

## 1. Merge & Source Provenance (Read-Only Inputs)

`MitoDAM_v2/` unifies the best verified components from all attached sources without modifying any original source folder or repository:

| Source | Reused Artifacts & Capabilities | Conflicts Pruned / Resolved |
| :--- | :--- | :--- |
| **Primary Drive Source (`MUSE/MitoDAM-Source/MitoDAM-source-v0.3.6.zip` + Phase C & D patches)** | Full 5-stage pipeline (`drive_scanner`, `deduplicator`, `metadata_engine`, `organizer`, `transaction_manager`), SQLite WAL schema + Stage 0 incremental cache, geometry-first `gallery_classifier` (`CLASSIFIER_VERSION=36`), `handwriting_detector`, `screenshot_detector`, `winrt_ocr`, `two_signal`, `semantic_index`, `people_index`, `photo_quality`, silent ONNX workers (`siglip_embedder`, `dinov3_embedder`, `face_embedder`), Liquid Glass UI + `QScroller` touch scrolling, plus previously unapplied **Phase C** (`deleted_recovery.py` ISO-BMFF carving, full decode validation, restore preview) and **Phase D** (`date_repair.py`, `event_clustering.py`, universal `events_taxonomy.json`). | Applied Phase C & D patches cleanly; wired `cluster_event_items`, `format_android_filename` (`YYYYMMDD_HHMMSS_mmm.<ext>`), strict standalone `Unknown / Not Possible` guardrail, and dynamic taxonomy matching directly into production core; removed model-manager/tier jargon from `SettingsDialog`; fixed Windows backslash path joins across 8 modules for true cross-platform execution. |
| **AG Local Drive Source (`AG local MitoDAM/MitoDAM`)** | Clean-room open-standards `src/mitodam/recovery/` package (NTFS `$MFT` with USA fixup + delta-LCN runlists, FAT32 BPB/LFN, exFAT VBR, 23 file signatures, `assess_target_safety` SSD/TRIM warnings), `assets/geo/gazetteer.sqlite`, `file_health.py`, `diagnostics.py`, `docs/RECOVERY_ENGINE.md`, and native ARM64 PowerShell helpers (`build_arm64.ps1`, `run_mitodam.ps1`, `run_tests.ps1`). | Removed banned-`subprocess` `rro_adapter.py` shim (violated zero-shell AST hardening) and bridged `mitodam.recovery` strictly in-process; updated `build_arm64.ps1` to stamp `_build_info.py` and use `assets/brand/`. |
| **Secondary Custom / Branding Source (`v0.3.6/assets/logo`, `assets/fonts`, `assets/sounds`)** | Finalized infinity ribbon logo PNGs, Outfit + Inter variable fonts, startup sound, and lockups — unified under `assets/brand/` alongside newly crafted non-neon platinum/silver **`MIT` + `O/D` infinity + `AM`** SVG/PNG/ICO brand marks (`mitodam_logo_infinity.svg`, `mitodam_mark_infinity.svg`, `mitodam_brand_icon_512.png`, `mitodam_brand.ico`). | Pruned experimental sound options `d..r` (kept default + `a/b/c`); replaced navy dark palette with true **Pitch-Black `#000000`** canvas + `#FFFFFF` text + neutral silver/white Liquid Glass hover states. |
| **GitHub Sources (`Diksuchi11/MitoDAM`, `Diksuchi11/The-ultimate-Memory-Manager`, `.github/workflows/build-windows.yml`)** | Windows build workflow (`build-windows.yml`), Inno Setup installer script (`installer/mitodam-setup.iss`), `installer/ARM64-NOTE.md`, and original memory-manager conceptual reference. | `Diksuchi11/MitoDAM` is private and not attached to the remote session's project resources (returned HTTP 403); all latest source, ARM64 scripts, and workflows were sourced directly from the synced `AG local MitoDAM` and `MUSE/MitoDAM-Source/v0.3.6` archives. |

---

## 2. Unified End-to-End "RRO" Pipeline

1. **Instant Drive Detection & Stage 0 Incremental Indexing (`core/drive_scanner.py`, `platform/`):**
   - Immediate detection of internal drives, folders, USB/pen drives, and external/phone storage mounts.
   - Stage 0 skip-caching keys on `(rel_path, size_bytes, microsecond fs_mtime_utc)` so unchanged files skip re-hashing and re-embedding in milliseconds.
2. **Pre-Scan Data Recovery Gate (`ui/views/recovery_dialog.py`, `core/deleted_recovery.py`, `recovery/`):**
   - Strictly separate from **Rollback**.
   - Asks before scanning/deduplication: *"Do you want to recover old deleted data from this drive/device (including files deleted months or years ago)?"*
   - **Yes:** Runs read-only multi-layer recovery (Recycle Bin `$I/$R`, `.Trash`/`FOUND.xxx` fragments, ISO-BMFF/JPEG/PNG/PDF signature carving, and clean-room NTFS/FAT32/exFAT metadata engine), reports per-file health/recoverability (`BEST` / `POOR` / `UNKNOWN`) and SSD/TRIM safety warnings, stages recovered files outside the source drive, and merges `[original_roots, recovered_dir]` before scanning/deduplication begins.
   - **No / Skip:** Proceeds directly to scanning existing files.
3. **Smart Categorization & Dual Browsing (`core/gallery_classifier.py`, `ui/views/gallery_view.py`, `ui/views/folders_view.py`):**
   - Apple Photos-style Gallery & Smart Utility Collections: **People**, **Pets**, **Places**, **Documents**, **Handwriting** (including off-center handwritten pages on desks/beside people), **Certificates / Photographed Docs**, **Receipts**, **Passports & IDs** (MRZ redaction, `Private_Sensitive\Passports_IDs`, zero `.xmp` sidecars), **Screenshots**, **Illustrations**, **Imports**, **Photos**, **Videos**.
   - Android-style Folder Manager (`All Files`, `Photos`, `Videos` filters) side-by-side with Gallery.
   - `MANUAL_TAG` user overrides are strictly preserved across scans, re-classification, and organization.
4. **Visual Deduplication, Similarity Slider & Best Keeper (`core/deduplicator.py`, `core/photo_quality.py`):**
   - Silent local vision/OCR stack (`SigLIP 2`, `DINOv3/DINOv2-Small`, `InsightFace buffalo_l`, `WinRT OCR`) with **zero** model-manager UI, download buttons, or runtime/provider jargon exposed to users.
   - Explicit similarity slider: `100%` (exact byte/pixel copies only), `97%` default (virtually identical shots/micro-shifts), lower settings for broader bursts, `90°/270°` rotations, and mild border-crop grouping.
   - Best Keeper ranks bursts by sharpness/focus, resolution/detail, framing (penalizing clipped faces), exposure, and metadata completeness with plain-English explanations.
5. **EXIF Date, Time & Location Prediction + Honest "Unknown" Guardrail (`core/date_repair.py`, `core/metadata_engine.py`):**
   - Precedence: `MANUAL_EDIT > EXIF > VIDEO_ATOM > XMP > FILENAME > NEIGHBOUR / CLUSTER_MAJORITY > FOLDER_DATE`.
   - Predicts closest likely date/time AND location (GPS centroid + offline `gazetteer.sqlite`) from correlated clusters, visual neighbors, and tight sibling folders.
   - **Strict Guardrail:** Standalone photos/videos with no authentic metadata and no reliable correlation are **never** guessed — they are explicitly marked `UNKNOWN` / `Unknown / Not Possible`.
6. **Optional Unified Android-Style Filename Standardization (`core/date_repair.py`, `core/transaction_manager.py`):**
   - Prompts the user whether to standardize photos/videos to `YYYYMMDD_HHMMSS_mmm.<ext>` (real sub-second ms when available, `_000` + collision-free `_01`/`_02` suffixes otherwise, `UNKNOWN_DATE_<stem>.<ext>` when timestamp is unknown) or preserve original filenames.
7. **Year / Month / Event Organization + Dry-Run + One-Click Rollback (`core/organizer.py`, `core/event_clustering.py`, `data/events_taxonomy.json`, `core/transaction_manager.py`):**
   - 36 data-driven global & Indian cultural events (`Wedding`, `Engagement`, `Haldi_Ceremony`, `Sangeet_Night`, `Mehndi_Ceremony`, `Wedding_Reception`, `Diwali`, `Sankranti_Pongal`, `Holi`, `Ugadi`, `Temple_Pilgrimage`, `Birthday`, `Graduation`, `Anniversary`, `Trip_Travel`, and `Death_Anniversary` with `respectful_private` handling).
   - Zero-mutation Dry-Run preview, RAW + sidecar locking, atomic move/quarantine into `_MitoDAM_Archive_Recovery`, and **One-Click Rollback** (strictly labeled **Rollback**) restoring exact original paths, bytes, and timestamps.

---

## 3. Cross-Platform Architecture & Rollout Roadmap

All hardware and OS bindings sit behind typed protocols in `src/mitodam/platform/interfaces.py` and `src/mitodam/platform/registry.py`:

| Rollout Phase | Target | Python / UI | Hardware Accelerator Plan | Native OCR | Drives & Backdrop |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 1 (Primary)** | **Windows 11 ARM64** (Snapdragon X Elite) | `.venv-arm64-py312` (`PySide6`, native `win_arm64` wheels) | `QNNExecutionProvider` (Hexagon NPU) → `DmlExecutionProvider` → `CPUExecutionProvider` | `WinRT OCR` (`Windows.Media.Ocr`) | Win32 IOCTL (`win32_drives.py`) + DWM Acrylic (`win32_dwm.py`) |
| **Phase 2** | **Windows x86_64** | Python 3.12 (`PySide6`, `win_amd64` wheels) | `DmlExecutionProvider` → `CUDAExecutionProvider` → `CPUExecutionProvider` | `WinRT OCR` (`Windows.Media.Ocr`) | Win32 IOCTL + DWM Acrylic |
| **Phase 3** | **macOS Apple Silicon** | Python 3.12 (`PySide6`, `macosx_arm64`) | `CoreMLExecutionProvider` (Apple Neural Engine) → `CPUExecutionProvider` | Apple Vision (`VNRecognizeTextRequest` adapter boundary) | `/Volumes` POSIX discovery (`_PosixDriveProvider`) + macOS vibrancy stub |
| **CI / Cloud Dev** | **Linux x86_64 / ARM64** | Headless `QT_QPA_PLATFORM=offscreen` | `CPUExecutionProvider` / OpenCV hybrid fallback | Absent-signal graceful fallback | POSIX mount discovery |

---

## 4. Cloud vs. Local Hardware Validation & Honest Real-World Limits

### Validated in Remote Linux Cloud Sandbox
- Full Python 3.12 + headless `PySide6` (`QT_QPA_PLATFORM=offscreen`) automated `pytest` suite covering scanning, Stage 0 cache, Pre-Scan Recovery Gate, clean-room recovery engine, utility/handwriting/certificate/passport classification, `100%` vs `97%` deduplication & Best Keeper ranking, EXIF prediction vs. `Unknown / Not Possible` guardrail, `YYYYMMDD_HHMMSS_mmm.<ext>` standardization, Indian & global event clustering, Dry-Run, and One-Click Rollback.
- Static AST security hardening (zero `subprocess`/`os.system`/`eval`/`exec`, zero unrequested network calls).

### Requires Local Windows 11 ARM64 Laptop Validation (`.venv-arm64-py312`)
- **Qualcomm Hexagon NPU (`QNNExecutionProvider`)** inference throughput with local ONNX weights (`MUSE/Models/` synced to `assets/models/`).
- **WinRT OCR (`Windows.Media.Ocr`)** live text/MRZ/handwriting Signal-2 confirmation on real camera photos.
- **Native Win32 DWM Acrylic/Dark titlebar & kinetic touchscreen scrolling** feel on Snapdragon X Elite display hardware.
- **Elevated NTFS `$MFT` fast-path & raw `\\.\X:` volume recovery** on real NTFS/exFAT drives.

### Honest Real-World Physical & Platform Limits
1. **SSD / NVMe TRIM:** Once Windows issues TRIM/UNMAP and SSD garbage collection runs (often within seconds–minutes), freed NAND blocks return zeros. No software can recover TRIMmed sectors.
2. **Overwritten Sectors & Heavy Fragmentation:** Overwritten sectors are permanently lost; raw signature carving recovers contiguous files reliably, while fragmented files without intact NTFS `$MFT` runlists recover partially and are honestly rated `POOR`.
3. **OpenCV ARM64 Video Codecs:** `opencv-python-headless` on Windows ARM64 relies on bundled FFmpeg/MSMF backends; rare proprietary camera codecs (e.g., 10-bit HEVC/ProRes) may require OS codec extensions for keyframe extraction.
4. **Standalone Unknown-Date Media:** Photos/videos stripped of EXIF/XMP/filename dates and completely isolated from any dated cluster or visual neighbor cannot be honestly dated — MitoDAM strictly marks them **`Unknown / Not Possible`** rather than fabricating dates.
