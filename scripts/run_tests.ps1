<#
.SYNOPSIS
    Runs the MitoDAM pytest suite using .venv-arm64-py312 when available (falling back to .venv-arm64).
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PytestArgs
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

if (-not $PytestArgs -or $PytestArgs.Count -eq 0) {
    $PytestArgs = @("-v", (Join-Path $RepoRoot "tests"))
}
& $PythonExe -m pytest @PytestArgs
exit $LASTEXITCODE
