# Local Vision & Face ONNX Models

MitoDAM v2 loads its silent local ONNX stack from this directory when present:
- `siglip2_base_patch16_224/` (`model_quantized.onnx` + `siglip2_utility_anchors.json`)
- `dinov3_vit_small/` (`model_quantized.onnx` + `.onnx_data`)
- `insightface_buffalo_l/` (`det_10g.onnx`, `w600k_r50.onnx`)

Large binary model weights (~1.9 GB) are intentionally excluded from Git; sync them from
Google Drive (`MUSE/Models/`) or run `scripts/download_vision_models.ps1` on Windows 11 ARM64.
When ONNX weights are absent (e.g. headless Linux CI), MitoDAM degrades cleanly to its
classical OpenCV/NumPy hybrid embedder without exposing any model-manager UI.
