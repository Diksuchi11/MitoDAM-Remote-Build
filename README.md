# MitoDAM v2 — Autonomous Digital Asset Manager (RRO: Repair • Restore • Organize)

MitoDAM v2 unifies local-first media indexing, read-only deleted-file recovery, Apple Photos-style Smart Collections + Android Folder Manager, precision visual deduplication (`100%` exact / `97%` near-duplicate) with Best Keeper ranking, honest EXIF date/location prediction (strict `Unknown / Not Possible` guardrail for standalone files), optional Android-style `YYYYMMDD_HHMMSS_mmm.<ext>` standardization, Indian & global Year/Month/Event organization, zero-mutation Dry-Run preview, and One-Click Rollback.

## Cross-Platform Target Roadmap
- **Primary Target:** Windows 11 ARM64 (`.venv-arm64-py312`, Qualcomm Hexagon NPU `QNNExecutionProvider`, `WinRT OCR`, `PySide6`)
- **Planned Rollout:** Windows x86_64 (`DirectML` / CPU) and macOS Apple Silicon (`CoreML` / Apple Vision) behind `src/mitodam/platform/` interfaces.

## Quick Start on Windows 11 ARM64
```powershell
git clone https://github.com/Diksuchi11/MitoDAM-Remote-Build.git MitoDAM_v2
cd MitoDAM_v2
py -3.12 -m venv .venv-arm64-py312
.\.venv-arm64-py312\Scripts\pip install --only-binary=:all: -r requirements.txt
.\.venv-arm64-py312\Scripts\pip install --no-deps -e .
.\scripts\run_tests.ps1
.\scripts\run_mitodam.ps1
```

See [docs/ARCHITECTURE_AND_STATUS.md](docs/ARCHITECTURE_AND_STATUS.md) for the full architecture, merge provenance, and honest physical/platform boundaries.
