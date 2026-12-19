# MitoDAM — Build, Test & Release Guide

## 1. Local Development Setup (ARM64 or x86_64)

Recommended Python runtime: **Python 3.12+** native for your host architecture (`win_arm64` on Snapdragon X Elite, `win_amd64` on Intel/AMD).

```powershell
cd C:\Users\dilee\MitoDAM
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\pip.exe install --no-deps -e .
```

## 2. Launching MitoDAM

```powershell
.\.venv\Scripts\python.exe -m mitodam.main
```

## 3. Running Automated Tests

```powershell
.\.venv\Scripts\pytest.exe
```

## 4. Packaging Standalone Windows Releases

* **Native Windows ARM64 (Snapdragon X Elite):**
  ```powershell
  .\scripts\build_arm64.ps1
  # Optional AOT Nuitka build:
  .\scripts\build_arm64.ps1 -UseNuitka
  ```
* **Native Windows x86_64 (Intel / AMD):**
  ```powershell
  .\scripts\build_x64.ps1
  # Optional AOT Nuitka build:
  .\scripts\build_x64.ps1 -UseNuitka
  ```

Outputs are generated in `dist\MitoDAM-win-arm64.zip` and `dist\MitoDAM-win-x64.zip` alongside SHA-256 checksum manifests.
