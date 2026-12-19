<#
.SYNOPSIS
    Launches MitoDAM using the unified Windows ARM64 Python 3.12 environment (.venv-arm64-py312),
    falling back cleanly to .venv-arm64 if absent.
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Py312 = Join-Path $RepoRoot ".venv-arm64-py312\Scripts\python.exe"
$PyLegacy = Join-Path $RepoRoot ".venv-arm64\Scripts\python.exe"

if (Test-Path $Py312) {
    $PythonExe = $Py312
} elseif (Test-Path $PyLegacy) {
    $PythonExe = $PyLegacy
} else {
    throw "No MitoDAM ARM64 virtual environment found (.venv-arm64-py312 or .venv-arm64)."
}

$env:PYTHONPATH = Join-Path $RepoRoot "src"
& $PythonExe -m mitodam.main @ExtraArgs
exit $LASTEXITCODE
