"""Offline: precompute SigLIP 2 Utility anchor text embeddings.

Phase 1 design (Master Plan + model research 2026-12-12): the SigLIP 2
text tower does NOT ship with MitoDAM. The ~6 Utility anchors are a fixed
prompt-ensemble set, so their text embeddings are computed once, here,
and shipped as a small JSON matrix
(``assets/models/siglip2_utility_anchors.json``). Runtime classification
is then one dot product per image — no text model, no tokenizer, no
network.

This script is a build-time tool only. It needs the text tower + tokenizer
downloaded separately (never bundled):

    onnx-community/siglip2-base-patch16-224-ONNX
      onnx/text_model_int8.onnx   SHA-256 3a0603d3a00c05a80a6ded4743c16a
                                  aac7b1e62cdcc7e362e7ce418659b96400
      tokenizer.json              (pads to 64, appends <eos>)

and the sandbox-only packages ``onnxruntime`` + ``tokenizers``.

Usage:
    python scripts/generate_siglip_anchors.py \
        --text-model /path/to/text_model_int8.onnx \
        --tokenizer  /path/to/tokenizer.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mitodam.workers.siglip_embedder import (  # noqa: E402
    ANCHOR_LABELS,
    ANCHOR_PROMPTS,
    SIGLIP_ANCHORS_FILE,
    SIGLIP_LOGIT_BIAS,
    SIGLIP_LOGIT_SCALE,
    SIGLIP_MODEL_TAG,
)

EXPECTED_TEXT_SHA256 = "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-model", required=True, help="text_model_int8.onnx (offline only)")
    parser.add_argument("--tokenizer", required=True, help="tokenizer.json from the same repo")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[1] / "assets" / "models" / SIGLIP_ANCHORS_FILE),
    )
    args = parser.parse_args()

    text_path = Path(args.text_model)
    digest = hashlib.sha256(text_path.read_bytes()).hexdigest()
    if digest != EXPECTED_TEXT_SHA256:
        print(f"SHA-256 mismatch for {text_path}: {digest} != {EXPECTED_TEXT_SHA256}", file=sys.stderr)
        return 1

    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer)
    session = ort.InferenceSession(str(text_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    embeddings: list[list[float]] = []
    for label in ANCHOR_LABELS:
        prompts = ANCHOR_PROMPTS[label]
        ids = np.array([tok.encode(p).ids for p in prompts], dtype=np.int64)
        # pooler_output = projected text embedding (verified identical to
        # the combined model's text_embeds, 2026-12-14).
        emb = np.asarray(session.run(None, {input_name: ids})[1], dtype=np.float32)
        emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
        mean = emb.mean(axis=0)
        mean = mean / max(float(np.linalg.norm(mean)), 1e-8)
        embeddings.append([round(float(x), 6) for x in mean])
        print(f"{label}: {len(prompts)} prompts -> 768-d anchor")

    payload = {
        "model": SIGLIP_MODEL_TAG,
        "source": "google/siglip2-base-patch16-224 via onnx-community/siglip2-base-patch16-224-ONNX (text_model_int8.onnx, offline only — text tower not shipped)",
        "logit_scale": SIGLIP_LOGIT_SCALE,
        "logit_bias": SIGLIP_LOGIT_BIAS,
        "labels": list(ANCHOR_LABELS),
        "prompts": {label: list(ANCHOR_PROMPTS[label]) for label in ANCHOR_LABELS},
        "embeddings": embeddings,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
