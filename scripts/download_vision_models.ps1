#Requires -Version 5.1
<#
.SYNOPSIS
    Download the tiered DINOv3 ViT int8 ONNX vision models for MitoDAM (2026-12-14).

.DESCRIPTION
    The .onnx files are ~412 MB in total and cannot live in the GitHub repo
    (GitHub rejects files over 100 MB, and the snapshot push tool caps at
    16 MB). They are therefore downloaded at build time from pinned
    Hugging Face URLs and verified against the SHA-256 hashes measured
    when the models were first fetched (see BUILD_2026-12-11-vision-model.md).
    After this step the models are bundled into the .exe by PyInstaller
    (scripts/mitodam.spec, assets/models) and everything runs on-device
    afterwards — no network, no telemetry, no cloud calls at runtime.

.PARAMETER Tiers
    Which tiers to fetch: All (default), Light, Standard, Max.

.EXAMPLE
    .\scripts\download_vision_models.ps1 -Tiers All
#>
param(
    [ValidateSet("All", "Light", "Standard", "Max")]
    [string]$Tiers = "All"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Get-Item $PSScriptRoot).Parent.FullName
$ModelsDir = Join-Path $RepoRoot "assets\models"
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

$Models = @(
    # DINOv3 ViT int8 tiers (vision-model switch, 2026-12-14). Each tier
    # is a graph + external-data sidecar pair; keep them together.
    # Auto uses Small (measured winner); Base/Large are Settings options.
    @{ Tier = "Light";    File = "dinov3_vit_small\model_quantized.onnx";      Url = "https://huggingface.co/onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX/resolve/main/onnx/model_quantized.onnx";      Sha256 = "7686e8c849202c4fdd67d1cd336449c29bdddbcca535d765d3014f50d04d516d" },
    @{ Tier = "Light";    File = "dinov3_vit_small\model_quantized.onnx_data"; Url = "https://huggingface.co/onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX/resolve/main/onnx/model_quantized.onnx_data"; Sha256 = "51572f7fc3c272eb574a70509ea1eeb7e674e5ca2cd96fec1632edb38983d529" },
    @{ Tier = "Standard"; File = "dinov3_vit_base\model_quantized.onnx";       Url = "https://huggingface.co/onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX/resolve/main/onnx/model_quantized.onnx";      Sha256 = "b746a7237f72ae08349d59fe688b39fb02d766cafe4901c5cf74220624501357" },
    @{ Tier = "Standard"; File = "dinov3_vit_base\model_quantized.onnx_data";  Url = "https://huggingface.co/onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX/resolve/main/onnx/model_quantized.onnx_data"; Sha256 = "ab851638488657a9511f23ac9d3352655994672abcb16b23dee730755ae1838b" },
    @{ Tier = "Max";      File = "dinov3_vit_large\model_quantized.onnx";      Url = "https://huggingface.co/onnx-community/dinov3-vitl16-pretrain-lvd1689m-ONNX/resolve/main/onnx/model_quantized.onnx";      Sha256 = "ffefdf347f83a081a5b1a972d01a1375ab8faf35f07504a05a0a36c0534975a6" },
    @{ Tier = "Max";      File = "dinov3_vit_large\model_quantized.onnx_data"; Url = "https://huggingface.co/onnx-community/dinov3-vitl16-pretrain-lvd1689m-ONNX/resolve/main/onnx/model_quantized.onnx_data"; Sha256 = "bd6671f3ee2106682759648d206b5ab695a938d9159584f31dfd9d5007ca95c5" },
    # Phase 1 (Master Plan, 2026-12-14): SigLIP 2 semantic layer (Signal 1).
    # Vision tower only — the text tower does NOT ship; Utility anchors are
    # precomputed offline into siglip2_utility_anchors.json (in the repo).
    @{ Tier = "All";      File = "siglip2_base_patch16_224_vision_int8.onnx"; Url = "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/main/onnx/vision_model_int8.onnx"; Sha256 = "0dd31785a2713f1113ef2272472165c69d580473dae38d7b47568ac587795e70" }
    # Phase 2 InsightFace buffalo_l (det_10g + w600k_r50) ships from the
    # official release zip, not a single file — handled after the loop
    # below (pinned URL + zip hash + per-file hashes). Non-commercial
    # weights — personal use only.
)

# InsightFace buffalo_l: download the pinned release zip, verify it,
# extract only det_10g.onnx + w600k_r50.onnx, verify both.
$InsightFaceDir = Join-Path $ModelsDir "insightface_buffalo_l"
$InsightFaceFiles = @(
    @{ File = "det_10g.onnx";    Sha256 = "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91" },
    @{ File = "w600k_r50.onnx";  Sha256 = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43" }
)
$insightFaceOk = $true
foreach ($f in $InsightFaceFiles) {
    $p = Join-Path $InsightFaceDir $f.File
    if (-not (Test-Path $p) -or (Get-FileHash $p -Algorithm SHA256).Hash.ToLower() -ne $f.Sha256) {
        $insightFaceOk = $false
    }
}
if ($insightFaceOk) {
    Write-Host "[OK] InsightFace buffalo_l already present and verified."
} else {
    $zipUrl = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
    $zipSha = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
    $zipPath = Join-Path $env:TEMP "buffalo_l.zip"
    Write-Host "[DL] InsightFace: $zipUrl"
    Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath
    if ((Get-FileHash $zipPath -Algorithm SHA256).Hash.ToLower() -ne $zipSha) {
        Remove-Item $zipPath -Force
        throw "SHA-256 mismatch for buffalo_l.zip. Deleted the bad file."
    }
    New-Item -ItemType Directory -Force -Path $InsightFaceDir | Out-Null
    $extractDir = Join-Path $env:TEMP "buffalo_l_extract"
    Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force
    foreach ($f in $InsightFaceFiles) {
        $srcFile = Get-ChildItem -Path $extractDir -Recurse -Filter $f.File | Select-Object -First 1
        if (-not $srcFile) { throw "$($f.File) not found in buffalo_l.zip" }
        Copy-Item $srcFile.FullName (Join-Path $InsightFaceDir $f.File) -Force
        $h = (Get-FileHash (Join-Path $InsightFaceDir $f.File) -Algorithm SHA256).Hash.ToLower()
        if ($h -ne $f.Sha256) { throw "SHA-256 mismatch for $($f.File): got $h" }
        Write-Host "[OK] InsightFace verified: $($f.File)"
    }
    Remove-Item $zipPath -Force
    Remove-Item $extractDir -Recurse -Force
}

foreach ($m in $Models) {
    if ($Tiers -ne "All" -and $m.Tier -ne "All" -and $m.Tier -ne $Tiers) { continue }
    $dest = Join-Path $ModelsDir $m.File
    New-Item -ItemType Directory -Force -Path (Split-Path $dest -Parent) | Out-Null
    $hash = $null
    if (Test-Path $dest) {
        $hash = (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower()
        if ($hash -eq $m.Sha256) {
            Write-Host "[OK] $($m.Tier) already present and verified: $($m.File)"
            continue
        }
        Write-Host "[WARN] $($m.File) present but hash mismatch — re-downloading."
    }
    Write-Host "[DL] $($m.Tier): $($m.Url)"
    Invoke-WebRequest -Uri $m.Url -OutFile $dest
    $hash = (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower()
    if ($hash -ne $m.Sha256) {
        Remove-Item $dest -Force
        throw "SHA-256 mismatch for $($m.File): got $hash, expected $($m.Sha256). Deleted the bad file."
    }
    Write-Host "[OK] $($m.Tier) verified: $($m.File)"
}
Write-Host "Vision models ready in $ModelsDir"
