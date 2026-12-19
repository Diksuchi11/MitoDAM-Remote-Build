# MitoDAM Clean-Room Open-Standards File-Recovery Engine

Package location: `src/mitodam/recovery/`

## 1. Design Provenance & REA Carryover Boundary

This module is a **100% clean-room implementation** written strictly from publicly documented filesystem and file-format specifications. No proprietary source code, licensing logic, or decompiled routines were copied.

### Directly Observed REA Sightings (`C:\re-lab\recuva64.exe`)
- **Binary identity & entropy** (REA `inspect_byte_entropy`, `ev_6327c5f4a8fda4d756690e7c25ed0b7d2aef3ac7ae3535f45d097828259dc0a7`): `8,152,664` bytes, `SHA-256: 1fd90402820539b60da545a75e5e216c779b342d15d05b70e97432ddd20ecfc0`, overall Shannon entropy `6.3138` (no whole-image packing observed; 7 small high-entropy runs >= 7.2 concentrated at `0x587000`–`0x7C2000`).
- **PE32+ import directory** (REA `inspect_pe_imports`, `ev_4cb13e9f49a4a24546061418f5a4585b224c0bd2eb63e526c6bad24c18964e52`): `amd64`, 19 DLLs / 647 imports (`imphash: 08fa24849725d66818ec7f538a01c549`). Observed `KERNEL32.dll` storage/volume/time imports include `CreateFileW`, `ReadFile`, `WriteFile`, `FlushFileBuffers`, `DeviceIoControl`, `SetFilePointerEx`, `FindFirstVolumeW`, `GetVolumeInformationW`, `GetDiskFreeSpaceExW`, `DosDateTimeToFileTime`, and `FileTimeToSystemTime`.
- **Explicit unknowns & host gap:** REA ran on `win32/arm64` without a native decompiler backend (`ghidra`: `unsupported_host` + unset `GHIDRA_INSTALL_DIR`; `ida`: unset `REA_IDA_MCP_CONFIG`; `hopper`/`kuna`: `unsupported_host`; `rizin`/`objdump`: not on `PATH`). Internal call graphs, runtime IOCTL codes, and embedded signature tables of `recuva64.exe` remain **unobserved/unknown**.

---

## 2. Architecture (`src/mitodam/recovery/`)

| Module | Responsibility |
| :--- | :--- |
| `models.py` | Pure-Python dataclasses & enums (`ScanMode`, `FilesystemType`, `RecoverySource`, `HealthFlag`, `TargetProfile`, `ClusterRun`, `FileSignature`, `SignatureMatch`, `RecoveredCandidate`, `ScanReport`, `WipeVerificationResult`). |
| `storage.py` | Strictly read-only `ReadOnlyBlockReader` interface, `ImageFileReader` (`.img`/`.dd` with enforced sector alignment), `Win32RawVolumeReader` (`CreateFileW(GENERIC_READ)` + `DeviceIoControl(IOCTL_DISK_GET_DRIVE_GEOMETRY_EX)` + `SetFilePointerEx` + `ReadFile`), `capture_readonly_image` (SHA-256-verified disk-image-first cloning with bad-sector isolation), `assess_target_safety` (SSD/TRIM & Active OS volume warnings), and `assert_safe_output_dir` (output isolation). |
| `signatures.py` | Declarative, extensible `SignatureRegistry` with 23 built-in open-standard signatures, strict false-positive header guards, and structural length/container parsers (BMP `bfSize`, RIFF/WEBP/AVI/WAV chunk size, PNG chunk walker `IHDR`..`IEND`, SQLite3 page count, ISO BMFF box walker + `.heic`/`.avif`/`.mov`/`.m4a`/`.mp4` brand refinement, ZIP EOCD + OOXML/EPUB/ODF refinement, JPEG SOI..EOI, PDF `%PDF-`..`%%EOF`). |
| `metadata_parsers.py` | Open-standards read-only metadata walkers for **NTFS** (`$MFT` with USA fixup restoration, `$STANDARD_INFORMATION`, `$FILE_NAME`, resident & multi-run delta-LCN `$DATA`, parent directory resolution), **FAT32** (BPB, FAT chain, deleted `0xE5` 8.3 & LFN entries), and **exFAT** (VBR, deleted `0x05`/`0x40`/`0x41` entry sets, `NoFatChain` contiguous handling). |
| `raw_carver.py` | Sector/cluster-aligned streaming `RawSignatureCarver` (with optional `scan_unaligned=True` mode for concatenated raw dumps) that fast-skips zero-filled sectors while tracking `zero_sectors_skipped` telemetry. |
| `engine.py` | `FileRecoveryEngine` supporting `QUICK_METADATA`, `DEEP_CARVE`, and `COMBINED` scan modes, offset-based `reconcile_candidates`, zero-write in-memory `preview_candidate` (image thumbnail/dimensions, text snippet, hex, TRIMmed-zero detection), structured logging (`mitodam.recovery`), and non-destructive `extract_candidate` / `extract_all` with SHA-256 auditing. |
| `wipe.py` | Strictly opt-in `verify_opt_in_overwrite` (disabled by default) requiring an explicit `WipeConfirmation` token, unconditionally refusing live volume devices / drive roots / OS directories, flushing (`fsync`), and performing read-back verification. |
| `cli.py` / `__main__.py` | `mitodam-recover` / `python -m mitodam.recovery` CLI supporting `triage`, `image`, and `scan` (`--mode`, `--preview`, `--extract`, `--json`) wired into MitoDAM's rotating log file (`mitodam.log`). |

## 3. MitoDAM UI, Worker & Packaging Integration

- **Core workflow (`src/mitodam/core/deleted_recovery.py`):** `DeletedFileRecoveryEngine.recover()` delegates Layer 3 (disk image or elevated volume scan) to `mitodam.recovery.FileRecoveryEngine` with configurable `scan_mode` and surfaces `assess_target_safety()` warnings in `RecoverySummary.safety_warnings`.
- **Desktop GUI (`src/mitodam/ui/views/recovery_dialog.py`, `src/mitodam/ui/main_window.py`, `src/mitodam/workers/pipeline_runner.py`):** `RecoverDeletedSetupDialog` displays live SSD/TRIM and active-OS-volume safety banners, supports selecting a static `.img`/`.dd` capture (disk-image-first workflow) and scan mode (`COMBINED` / `QUICK_METADATA` / `DEEP_CARVE`), and forwards options through `RecoverDeletedWorker`.
- **CLI & Packaging (`pyproject.toml`, `scripts/mitodam.spec`):** Registered `mitodam-recover` console script and added all `mitodam.recovery.*` modules to PyInstaller `hiddenimports` for Windows ARM64 and x86_64 builds.

---

## 4. Known Limitations & Honest Physical Boundaries

1. **SSD / NVMe TRIM & Wear-Leveling:** Once the OS issues TRIM/UNMAP and the SSD controller runs garbage collection, deleted LBAs return `0x00` bytes (or unmapped data). MitoDAM flags zero-filled clusters with `HealthFlag.TRIMMED_OR_ZERO_FILLED` and skips them during default extraction. Likewise, logical file overwrites on flash media do not guarantee physical erasure of prior NAND pages.
2. **Fragmentation Without Intact Metadata:** When NTFS `$MFT` runlists are intact, `FileRecoveryEngine` reassembles multi-run fragmented files accurately. When metadata is overwritten (or FAT32 clears the FAT chain on deletion), raw signature carving can only recover contiguous extents reliably; suspected fragmentation is surfaced via `HealthFlag.LIKELY_FRAGMENTED`.
3. **Encryption (BitLocker / EFS / VeraCrypt / Encrypted Archives):** Encrypted volumes or files lack plaintext headers and appear as high-entropy data unless decrypted at the volume or key layer prior to scanning.
4. **Live OS Volumes & Privileges:** Reading raw Windows volumes (`\\.\X:`) via `Win32RawVolumeReader` requires Administrator privileges. Active OS volumes continuously allocate and overwrite deleted space; capturing a read-only disk image to separate storage before recovery is strongly recommended.
5. **Architecture Compatibility:** Pure Python stdlib + `ctypes` Win32 APIs (no x86-only C extensions), supporting native Windows ARM64 (`win_arm64`) and Windows x86_64 (`win_amd64`).
