# MitoDAM — Walkthrough (per GEMINI.md rule 4)

One phase at a time, verified with automated tests, summary written here,
pause for user review before the next phase. Working copy:
`~/workspace/mitodam_work/` (copied from the audit baseline
`~/workspace/mitodam_docs/audit_src/`, which stays byte-identical).
Drive rule (2026-12-10, user authorisation): build and test in this
working copy first, sandbox tests only, and upload a change to the
Google Drive MitoDAM folder only after its tests pass and it is
recorded in BUILD_2026-12-10.md. Do not upload untested code, do not
share or publish anywhere else. No code in this copy has been run
against a real drive; tests use synthetic files under `tmp_path` only.

## Phase status (from audit v2, 2026-12-08)

- Phase 1 Foundation / persistence / Win32 platform: implemented.
- Phase 2 Two-tier dedupe (Blake3 exact + pHash/dHash visual + embeddings):
  implemented; ONNX models absent, Stage C falls back to hybrid CV.
- Phase 3 Metadata / organizer / transactions: implemented; dry-run +
  one-click rollback; no `os.remove` / `shutil.rmtree` on user files in `src/`.
- Phase 4 PySide6 UI + workers: implemented (22 UI files, 8,236 lines);
  Liquid Glass is simulated QPainter over DWM Acrylic, no per-panel blur.
- Phase 5 Packaging: build scripts + PyInstaller spec exist; no `.exe`
  built in this build package. Packaging is LAST, after base + cloud.

## Canonical-stack decision (2026-12-09, week1-plan.md §1)

**`src/mitodam` is canonical. `backend/` is frozen, not deleted.**
Evidence: `src/` is the PLAN.md tree, uses Blake3, has the only schema
supporting dry-run / quarantine / one-click rollback, has zero external CLI
dependencies, no listening socket, and is offline-first. `backend/` uses
SHA-256 (incompatible digests), has no rollback journal, hard-requires an
external `exiftool.exe`, runs a FastAPI server on 127.0.0.1:8765 nothing
uses, and downloads models on first run. `backend/__init__.py` now carries
the frozen-reference header. Do not delete `backend/`; do not import it
from `src/`. Harvest only the SigLIP2 concept (Phase 2) and the
torture-test template.

## Step 0 — deleted recovery (user decision 2026-12-08)

Full-drive raw carve is IN v1, not just Recycle Bin + fragments.
Current carver is capped (128 MB scan, max 500 files, max 20 MB each,
contiguous JPEG/PNG/PDF only) and has a chunk-boundary bug: files
straddling a 2 MB chunk or larger than 2 MB are silently lost. R1–R2
(quality rating + validator) are in this build package. R3–R6 (fix the
boundary bug, lift caps, time-box + resume, stream records, % of drive)
are NOT in this package — separate, riskier diffs, with the fallback of
Recycle Bin + fragments + time-boxed partial carve if R3 proves too big.

## Compressed build, 10 Dec 2026 — target: usable Windows v1 by 20 Dec 2026

New deadline (2026-12-10): try to finish a usable Windows v1 by
20 Dec 2026 — 10 days, a stretch against the 5–6 week plan. Aim is a
Windows base v1 usable by 20 Dec, with cloud and `.exe` to follow in
that order if they cannot all fit. Smoke test on the Snapdragon laptop
is the immediate blocker.

This package (BUILD_2026-12-10.md):
1. Backend frozen header + this walkthrough.
2. Speed instrumentation F5: per-stage timing/counts/cache-skips in
   `DedupSummary` — measurement first, no threshold/accuracy change.
3. Speed fix F1 only: Stage A2 pixel-blake3 gated on dimension
   collision — a pixel twin must share dimensions, so skipping
   non-colliders cannot lose a true positive. QC correction found
   during this build: width/height in the catalog are NULL at A2
   time on a first run (Stage B populates them later), so a pure-SQL
   dimension gate never fires on run 1. The gate therefore takes
   dimensions from the catalog where known, and otherwise from a
   cheap Pillow header read (`Image.open().size`, no pixel decode);
   files whose dimensions cannot be determined are kept.
4. Quality rating R1–R2: `quality` / `size_match` / `validated` on
   `RecoveredFileRecord` + `validate_recovered_file()`.
5. `numpy`: LEFT UNPINNED in `src` requirements. The only version in
   the local copy is the frozen `backend/requirements.txt` pin
   (`numpy==2.5.5`), which is not evidence for a `src/` win_arm64
   wheel. Do not guess the version — it is a smoke-test item: record
   which version installs under `--only-binary=:all:` on ARM64.

## Order of work (user decision, 9 Dec 2026)

1. Windows base (ARM64 + x86_64) first.
2. Then cloud, opt-in only: Google Photos, Google Drive, OneDrive
   incl. university/organisation accounts (5 TB), iCloud if possible —
   fallback is import iCloud Photos into Google Photos, then sort.
   If nothing is connected, fully local.
3. Then the one-click `.exe` installer last.
4. Then Mac (Apple Silicon), Android (Play Store), iOS (App Store)
   from the same base.

## Config drift (documented, not silently changed)

- `config.py`: `temporal_gap_hours=2.0` (PLAN: 6 h),
  `gps_split_meters=100.0` (PLAN: 25 km). Deliberate tighter
  clustering, user-adjustable in Settings.

## QC (user requirement 2026-12-10)

QC check is mandatory at every step, not just at the end. Muse must
QC internally and deliver a checked, finished output — the user is
not the final verifier. Each build package therefore lists: diffs
applied, tests run in the Linux sandbox (synthetic files only),
pass/fail per test, and what still needs the Windows smoke test.

## Build 2 (2026-12-10 evening, BUILD_2026-12-10b.md)

- F2 one decode per file; F3 Stage C only on Stage B LSH candidates +
  1% safety sample; F3b rotation-aware LSH fix (rotated copies match
  via dhash_rot90/rot270 companions).
- Gallery cards 10–11: Duplicates + Passports/IDs (tag only, no MRZ/ID
  text stored). Events taxonomy proof set (15 events).
- Recovery: 2 MB chunk-boundary bug fixed, time-boxed raw carve
  (Full/30/60/120 min) with checkpoint + resume, progress as % of drive.
- Tests: 33 passed, 6 pre-existing Linux failures (same as baseline).

## Build 3 — cloud phase, end-to-end test report, security audit (2026-12-10, BUILD_2026-12-10c.md)

Target: 99% done except logos and the .exe. The user tests ONLY the
final version; Muse does all sandbox test/QC. Logos are sent by the
user only when Muse says it is at 99% — do NOT ask for them before then.

1. Cloud phase (`src/mitodam/cloud/`): opt-in only, metadata-first, no
   bulk download, no MitoDAM server. Google Photos (Picker API — no
   silent full-library listing claimed), Google Drive (v3, md5 Tier 1,
   delta sync, folder moves with rollback), OneDrive personal +
   organisation (Graph, quickXorHash, admin-consent error surfaced
   explicitly). Tokens in Windows Credential Manager (DPAPI-backed
   CredWriteW) or, in tests only, an in-memory store — never plain
   text in SQLite. iCloud: NO public Photos API exists for a
   third-party Windows app — honest routes only: iCloud-for-Windows
   local sync folder (physical re-filing OFF by default) and the
   user-initiated transfer to Google Photos (10-photo sample first).
   No live transport in this build: providers use an injected
   transport; the default raises before any socket is opened.
2. End-to-end test report (`TEST_RESULTS.md` + `test_results.jsonl`,
   generator `tests/generate_synthetic_corpus.py`, seed 20261209):
   S100 precision 1.0 / recall 0.9167 / F1 0.9565, near-miss FP 0;
   S1000 precision/recall/F1 0.9799, near-miss FP 0; rollback
   byte-for-byte in both. Known limits recorded in the report: 10%
   centre crop is the recall boundary; one merged pair of distinct
   synthetic scenes at S1000 (VIS_0049 + VIS_0054); flat corpus
   (backslash rel_path sandbox bug); S10k and multi-day wedding
   cohesion not proven here. All numbers are Linux-sandbox numbers —
   the speed targets are NOT claimed as met on Snapdragon.
3. Security audit (in BUILD_2026-12-10c.md): only two network call
   sites, both opt-in Gemini (empty key by default); no secrets in
   code; `src/` requirements unpinned (recorded, not guessed);
   `os.unlink` only after hash-verified copy or for MitoDAM's own
   temp/XMP files. Open findings: Gemini key is sent as a URL query
   parameter (move to `x-goog-api-key` header at Windows verification);
   Gemini key is in-memory only in AppSettings (move to Credential
   Manager if persistence is ever added); live cloud exit gate still
   needs a real test account on Windows.
4. Full unit sweep: 51 passed, 6 failed — the same 6 pre-existing
   Linux Windows-path failures as the untouched baseline. No regressions.

## Build 4 — one-click .exe preparation, 99% (2026-12-10, BUILD_2026-12-10d.md)

Target: 99% done except the logos and the Windows .exe build itself.
The user tests ONLY the final version; Muse does all sandbox test/QC.
Logos are sent by the user only when Muse reports 99% — do NOT ask
for them before then.

1. Packaging review — four real gaps found in the existing spec/scripts
   and fixed, each with a reason in BUILD_2026-12-10d.md:
   - `scripts/mitodam.spec` did NOT bundle `events_taxonomy.json`
     (Build 2 data file; `load_events_taxonomy()` opens it via a
     `__file__`-relative path, so the frozen app could not find it).
     Now in `datas` as `mitodam/data`.
   - `mitodam.cloud` (Build 3) is imported by nothing in `src/` yet,
     so PyInstaller static analysis would have dropped the whole
     cloud package from the bundle. Now listed in `hiddenimports`.
   - `scipy` / `pywt` were dead hidden imports — imported nowhere in
     `src/`, listed nowhere in `requirements.txt`. Removed.
   - `pyproject.toml` was MISSING from the working copy (it lives in
     Drive and in `mitodam_docs/`; the audit copy never carried it),
     yet both build scripts run `pip install --no-deps -e .`, which
     fails without it. Restored byte-identical to Drive, and its
     `package-data` now also ships `data/*.json`. Both build scripts'
     Nuitka paths now also include `events_taxonomy.json`.
   - `assets/` exists in Drive (icons `mitodam.ico` +
     `mitodam_logo.png`, geo `gazetteer.sqlite`, fonts Inter) but was
     never copied into the working copy — the audit downloader skipped
     binary asset dirs. The spec guards each assets dir with
     `exists()`, so a build from this working copy skips them, while a
     build from the Drive copy includes them. The build scripts
     regenerate the placeholder brand assets with
     `scripts/generate_brand_assets.py` when the `.ico` is missing.
     The real company/product logos replace the placeholder
     `mitodam.ico` / `mitodam_logo.png` in Drive at the last step
     only. (Build 4 report first said assets did not exist at all —
     corrected here after listing the Drive assets folder.)
2. Security fix — Build 3 open finding 1, fixed: the Gemini API key
   was sent as a URL query parameter in both call sites
   (`organizer.py` event naming, `deduplicator.py` cloud-vision
   escalation). It is now sent as the `x-goog-api-key` header.
   Verified by 6 new sandbox tests in
   `tests/unit/test_packaging_build4.py` (captured `Request` objects,
   no network): header present, key absent from the URL in both call
   sites, fallback still works when the call fails, spec/pyproject
   checks, and a guard test that no `?key=` remains in either file.
   Gemini key storage stays in-memory only (Build 3 open finding 2 —
   Credential Manager if persistence is ever added).
3. Linux PyInstaller dry run — spec validation only (see
   BUILD_2026-12-10d.md). A Linux build CANNOT produce a Windows
   `.exe`; the real `.exe` is built on Windows (commands in the
   packaging checklist below). No `.exe` was faked.
4. Full unit sweep: see BUILD_2026-12-10d.md for counts vs the Build 3
   baseline (51 passed, 6 pre-existing Linux Windows-path failures).

## Packaging checklist (Windows — the final build step)

Run on the Windows machine, in PowerShell, from the MitoDAM repo root
(Drive copy, after the logo step):

1. Clean venv, ARM64 Python 3.12+: `python -m venv .venv-arm64`,
   then `.\.venv-arm64\Scripts\pip.exe install --only-binary=:all: -r requirements.txt`
   and `.\.venv-arm64\Scripts\pip.exe install --no-deps -e .`
   Record which `numpy` version installs — it is still unpinned
   (ARM64 wheel check outstanding).
2. `.\scripts\build_arm64.ps1` (and `.\scripts\build_x64.ps1` on an
   x86_64 machine with native AMD64 Python). Each must end with
   `[SUCCESS] Standalone … executable: …\MitoDAM.exe` plus a
   `dist\MitoDAM-win-<arch>.zip` and its `.sha256` file.
3. Network-unplugged launch check: disconnect network (or disable the
   adapter), launch `dist\arm64\MitoDAM\MitoDAM.exe`, confirm splash
   (<1 s) then the main window, with NO network prompt, NO error
   dialog, and NO upload. Cloud features must stay disabled until the
   user connects them; Gemini must stay off with an empty key.
   Reconnect, then repeat the launch with network on.
4. Smoke the bundled app on a SMALL synthetic folder only (never the
   4 TB drive): scan → dedupe → dry-run → rollback, and confirm the
   event taxonomy loads (no `events_taxonomy.json` error in
   `%LOCALAPPDATA%\MitoDAM\logs\mitodam.log`).
5. One-click installer: the `.zip` + `.exe` above ARE the portable
   release; a true one-click installer (Inno Setup / MSIX) and code
   signing are still open items for the final Windows pass — record
   the signing certificate decision then, do not ship unsigned and
   call it finished.
6. What the installer / app must NEVER do: auto-delete any user file,
   send any photo/thumbnail off the device, enable telemetry, or
   require a network connection to launch.

## Still to do (after Build 4)

- Logos at 99%: when Muse reports 99%, the user sends the company
  and product logos; replace `assets/icons/mitodam.ico` +
  `assets/icons/mitodam_logo.png` (generated placeholders) and
  re-run the brand-asset step — ONLY the logos change at the last.
- Windows `.exe` build (checklist above) + final-version test on the
  user's Snapdragon laptop (he tests only the final version):
  launch, ARM64 wheels, Qt UI, S10k, multi-day wedding cohesion,
  live cloud accounts, real speed measurement, signing decision.
