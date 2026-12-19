#!/usr/bin/env python3
"""HISTORICAL (superseded 2026-12-14 by BUILD_2026-12-14-vision-model-switch.md;
DINOv2/ConvNeXt model files no longer bundled, so this will not run as-is).

Phase 2 measurement: DINOv3 ConvNeXt vs DINOv2-Large near-duplicate
verification on the seeded synthetic corpus (seed 20261209).

Method (Master Plan Stage 2 gating, exactly):
- Candidate pair: SigLIP 2 cosine > 0.88 OR |capture dt| < 10 s.
- Near-duplicate verdict: verifier cosine >= 0.92 AND aspect match.
- Ground truth: manifest duplicate groups (exact + visual transforms).
- Also reports each verifier's best-F1 threshold sweep and a fused
  (hybrid + verifier) variant, plus per-image embed time.

Verifiers: DINOv3 ConvNeXt-Small int8, ConvNeXt-Tiny int8 (pure
pooler), DINOv2-Large fused 512-d (the shipped Stage C embedding:
mean of hybrid + DINOv2-L CLS projection).

Sandbox Linux CPU numbers only — relative comparison, not a
Snapdragon speed claim. Synthetic scenes, not real photos.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="S100")
    ap.add_argument("--out", required=True, help="corpus dir")
    args = ap.parse_args()

    from generate_synthetic_corpus import generate

    out = Path(args.out)
    manifest = generate(out, args.size, seed=20261209)
    files = [
        f for f in manifest["files"]
        if f["kind"] in ("photo", "photo_no_exif", "near_miss")
    ]
    paths = [out / f["rel_path"] for f in files]
    groups = [f["group"] for f in files]
    times = [
        datetime.fromisoformat(f["capture_time"]).timestamp() if f["capture_time"] else None
        for f in files
    ]
    print(f"images: {len(files)}  duplicate-group members: {sum(1 for g in groups if g)}")

    from PIL import Image

    sizes = []
    for p in paths:
        with Image.open(p) as im:
            sizes.append((im.width, im.height))

    # --- Embeddings ---------------------------------------------------
    from mitodam.workers.dinov3_embedder import Dinov3Embedder, aspect_ratios_match
    from mitodam.workers.siglip_embedder import SiglipSemanticEngine, load_rgb_for_semantic
    from mitodam.workers.vision_embedder import VisionEmbeddingEngine, compute_hybrid_visual_embedding

    rgbs = [load_rgb_for_semantic(p) for p in paths]

    def timed(label, fn):
        t0 = time.perf_counter()
        vecs = fn()
        dt = time.perf_counter() - t0
        print(f"{label}: {dt:.1f}s total, {dt / len(paths) * 1000:.0f} ms/image")
        return np.stack(vecs), dt / len(paths)

    siglip = SiglipSemanticEngine()
    sig_vecs, _ = timed("SigLIP2 int8", lambda: [v for v, _ in siglip.score_rgb_batch(rgbs)])

    verifiers: dict[str, tuple[np.ndarray, float]] = {}
    for variant in ("small", "tiny"):
        eng = Dinov3Embedder(variant=variant)
        verifiers[f"dinov3-convnext-{variant}-int8"] = timed(
            f"DINOv3 {variant}", lambda e=eng: e.embed_rgb_batch(rgbs)
        )

    dinov2 = VisionEmbeddingEngine(model_path=ROOT / "assets" / "models" / "dinov2_vitl14.onnx")
    print("DINOv2 engine:", dinov2.accelerator_info)
    verifiers["dinov2-large-fused512 (shipped)"] = timed(
        "DINOv2-L fused", lambda: dinov2.embed_rgb_batch(rgbs)
    )

    # Fused DINOv3-Small + hybrid (same recipe as shipped DINOv2 fusion)
    hybrid = np.stack([compute_hybrid_visual_embedding(r) for r in rgbs])
    small = verifiers["dinov3-convnext-small-int8"][0]
    rng = np.random.default_rng(20261211)
    proj = rng.standard_normal((768, 512)).astype(np.float32) / np.sqrt(768)
    fused = hybrid + (small @ proj)
    fused = fused / np.linalg.norm(fused, axis=1, keepdims=True)
    verifiers["dinov3-small+hybrid fused512"] = (fused.astype(np.float32), float("nan"))

    # --- Pair evaluation ---------------------------------------------
    pairs = list(itertools.combinations(range(len(files)), 2))
    truth = np.array([bool(groups[i]) and groups[i] == groups[j] for i, j in pairs])
    sig_cos = np.array([float(sig_vecs[i] @ sig_vecs[j]) for i, j in pairs])
    dt_ok = np.array([
        times[i] is not None and times[j] is not None and abs(times[i] - times[j]) < 10
        for i, j in pairs
    ])
    candidate = (sig_cos > 0.88) | dt_ok
    aspect_ok = np.array([aspect_ratios_match(sizes[i], sizes[j]) for i, j in pairs])
    print(f"pairs: {len(pairs)}  truth dup pairs: {truth.sum()}  "
          f"candidates (SigLIP>0.88 or dt<10s): {candidate.sum()}  "
          f"truth covered by gate: {(candidate & truth).sum()}/{truth.sum()}")

    results = {}
    for name, (vecs, per_img) in verifiers.items():
        cos = np.array([float(vecs[i] @ vecs[j]) for i, j in pairs])
        verdict = candidate & (cos >= 0.92) & aspect_ok
        tp = int((verdict & truth).sum()); fp = int((verdict & ~truth).sum()); fn = int((~verdict & truth).sum())
        p, r, f = _prf(tp, fp, fn)
        # Best-F1 sweep (gated + aspect, threshold free)
        best = (0.0, 0.0, 0, 0, 0)
        for th in np.arange(0.50, 0.995, 0.01):
            v = candidate & (cos >= th) & aspect_ok
            tp2 = int((v & truth).sum()); fp2 = int((v & ~truth).sum()); fn2 = int((~v & truth).sum())
            _, _, f2 = _prf(tp2, fp2, fn2)
            if f2 > best[1]:
                best = (float(th), f2, tp2, fp2, fn2)
        # Cosine separation stats
        dup_cos = cos[truth]; non_cos = cos[~truth & candidate]
        results[name] = {
            "plan_gate_0.92": {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                               "tp": tp, "fp": fp, "fn": fn},
            "best_threshold": {"threshold": round(best[0], 2), "f1": round(best[1], 4),
                               "tp": best[2], "fp": best[3], "fn": best[4]},
            "dup_cosine_min": round(float(dup_cos.min()), 4) if dup_cos.size else None,
            "dup_cosine_median": round(float(np.median(dup_cos)), 4) if dup_cos.size else None,
            "candidate_nondup_cosine_max": round(float(non_cos.max()), 4) if non_cos.size else None,
            "ms_per_image": None if per_img != per_img else round(per_img * 1000),
        }
        print(f"\n{name}")
        print(f"  plan gate cos>=0.92: P={p:.4f} R={r:.4f} F1={f:.4f} TP={tp} FP={fp} FN={fn}")
        print(f"  best threshold {best[0]:.2f}: F1={best[1]:.4f} TP={best[2]} FP={best[3]} FN={best[4]}")
        print(f"  dup cos min/med: {dup_cos.min():.3f}/{np.median(dup_cos):.3f}  "
              f"candidate non-dup cos max: {non_cos.max() if non_cos.size else float('nan'):.3f}")

    summary = {
        "size": args.size, "seed": 20261209, "images": len(files),
        "pairs": len(pairs), "truth_dup_pairs": int(truth.sum()),
        "candidates": int(candidate.sum()),
        "truth_covered_by_gate": int((candidate & truth).sum()),
        "verifiers": results,
    }
    Path(args.out, "dinov3_measurement.json").write_text(json.dumps(summary, indent=2))
    print("\n" + json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
