<#
.SYNOPSIS
    Builds a native Windows ARM64 standalone desktop release of MitoDAM (Snapdragon X Elite).
.PARAMETER PythonExe
    Path to a native Windows ARM64 Python 3.12+ interpreter.
.PARAMETER UseExistingEnv
    Reuse the specified Python environment directly if all dependencies & PyInstaller are already installed.
.PARAMETER UseNuitka
    Optional switch to compile with Nuitka (--standalone) instead of PyInstaller.
#>
[CmdletBinding()]
param(
    [string]$PythonExe = "python",
    [switch]$UseExistingEnv,
    [switch]$UseNuitka
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Py312Venv = Join-Path $RepoRoot ".venv-arm64-py312"
$LegacyVenv = Join-Path $RepoRoot ".venv-arm64"
$VenvDir  = if (Test-Path (Join-Path $Py312Venv "Scripts\python.exe")) { $Py312Venv } elseif (Test-Path (Join-Path $LegacyVenv "Scripts\python.exe")) { $LegacyVenv } else { $Py312Venv }
$DistRoot = Join-Path $RepoRoot "dist\arm64"
$BuildTmp = Join-Path $RepoRoot "build\arm64"

Write-Host "=== MitoDAM Native Windows ARM64 Build ===" -ForegroundColor Cyan

# 1. Strict Architecture Guard
$DetectedArch = & $PythonExe -c "import platform; print(platform.machine().upper())"
if ($DetectedArch -ne "ARM64") {
    throw "Architecture mismatch! Expected native ARM64 Python interpreter, got '$DetectedArch'. Refusing to build an emulated binary."
}
Write-Host "[OK] Verified native Python architecture: $DetectedArch" -ForegroundColor Green

# 2. Select or Provision Native ARM64 Environment
if ($UseExistingEnv) {
    $BuildPython = $PythonExe
    Write-Host "[OK] Reusing verified ARM64 environment: $BuildPython" -ForegroundColor Green
} else {
    if (-not (Test-Path $VenvDir)) {
        Write-Host "Creating isolated venv at $VenvDir ..."
        & $PythonExe -m venv $VenvDir
    }
    $BuildPython = Join-Path $VenvDir "Scripts\python.exe"
    $VenvPip     = Join-Path $VenvDir "Scripts\pip.exe"

    & $BuildPython -m pip install --upgrade pip
    Write-Host "Installing ARM64 prebuilt wheels (--only-binary=:all:)..."
    & $VenvPip install --only-binary=:all: -r (Join-Path $RepoRoot "requirements.txt")
    & $VenvPip install --no-deps -e $RepoRoot
}

$env:PYTHONPATH = Join-Path $RepoRoot "src"

# 3. Stamp build metadata, ensure brand assets, & seed offline GeoNames reverse-geocoder DB
& $BuildPython (Join-Path $PSScriptRoot "generate_build_info.py") --arch ARM64 --target windows-arm64
$IcoPath = Join-Path $RepoRoot "assets\brand\mitodam_brand.ico"
if (-not (Test-Path $IcoPath)) {
    $IcoPath = Join-Path $RepoRoot "assets\icons\mitodam.ico"
}
if (-not (Test-Path $IcoPath)) {
    & $BuildPython (Join-Path $PSScriptRoot "generate_brand_assets.py")
}
& $BuildPython -c "from mitodam.core.organizer import OfflineGazetteer; g = OfflineGazetteer(); print('Gazetteer ready:', g.db_path)"

# 4. Package Standalone Executable (PyInstaller default, or Nuitka opt-in)
New-Item -ItemType Directory -Force -Path $DistRoot | Out-Null
New-Item -ItemType Directory -Force -Path $BuildTmp | Out-Null

if ($UseNuitka) {
    Write-Host "Packaging with Nuitka (ARM64 standalone)..." -ForegroundColor Cyan
    & $BuildPython -m nuitka `
        --standalone `
        --enable-plugin=pyside6 `
        --windows-console-mode=disable `
        --windows-icon-from-ico="$IcoPath" `
        --include-data-files="$RepoRoot\src\mitodam\db\schema.sql=mitodam/db/schema.sql" `
        --include-data-dir="$RepoRoot\assets\geo=assets/geo" `
        --include-data-dir="$RepoRoot\assets\icons=assets/icons" `
        --include-data-dir="$RepoRoot\assets\fonts=assets/fonts" `
        --output-dir="$DistRoot" `
        --output-filename="MitoDAM.exe" `
        (Join-Path $RepoRoot "src\mitodam\main.py")
    $BundleDir = Join-Path $DistRoot "main.dist"
} else {
    Write-Host "Packaging with PyInstaller (ARM64 --onedir)..." -ForegroundColor Cyan
    & $BuildPython -m PyInstaller `
        --clean `
        --noconfirm `
        --distpath "$DistRoot" `
        --workpath "$BuildTmp" `
        (Join-Path $PSScriptRoot "mitodam.spec")
    $BundleDir = Join-Path $DistRoot "MitoDAM"
}

$ExePath = Join-Path $BundleDir "MitoDAM.exe"
if (-not (Test-Path $ExePath)) {
    throw "Expected standalone executable was not created at $ExePath"
}

# 5. Zip Portable Release & Emit SHA-256 Checksum
$ZipPath = Join-Path $RepoRoot "dist\MitoDAM-win-arm64.zip"
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path "$BundleDir\*" -DestinationPath $ZipPath -CompressionLevel Optimal

$Hash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash
"$Hash  MitoDAM-win-arm64.zip" | Set-Content -Encoding ASCII (Join-Path $RepoRoot "dist\MitoDAM-win-arm64.sha256")

Write-Host "[SUCCESS] Standalone ARM64 executable: $ExePath" -ForegroundColor Green
Write-Host "[SUCCESS] Portable ARM64 archive:      $ZipPath" -ForegroundColor Green
Write-Host "SHA-256: $Hash"
