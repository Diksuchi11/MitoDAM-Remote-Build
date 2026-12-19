"""Patch the onnx-community DINOv3 ConvNeXt ONNX export so ONNX Runtime loads it.

Measured 2026-12-14: every onnx-community DINOv3 ConvNeXt export
(fp32 and int8, Tiny and Small) fails ORT session creation with a
Loop/If type-inference error. The export's shape-computation Loop
builds a sequence of ones as float32 (``tmp_14 = [1.]``) and then
Concats it with int64 shape values — a type error ORT rejects even
with graph optimisation disabled. The values are shape integers, so
the correct fix is purely type metadata:

1. ``tmp_14`` initializer float32 [1.] -> int64 [1]
2. sequence element types seq(tensor(float)) -> seq(tensor(int64))
3. ``SequenceEmpty`` gains ``dtype=7`` (int64; default is float)
4. ``ones``/``shape*`` value_info float -> int64

No weights, topology, or numeric values change. The external-data
files (``model_quantized.onnx_data``) are untouched and keep their
published Hugging Face SHA-256; only the small graph file's hash
changes. Idempotent: running it on a patched graph is a no-op.

Usage: python scripts/patch_dinov3_onnx.py <model.onnx> [...]
Requires the ``onnx`` package (build-time only, not a runtime dep).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

_SHAPE_VALUE_NAMES = {"ones", "shape", "shape_10", "shape_11", "tmp_14"}
_INT64 = onnx.TensorProto.INT64
_FLOAT = onnx.TensorProto.FLOAT


def patch_graph(model: onnx.ModelProto) -> int:
    """Apply the type-metadata fixes in place. Returns the fix count."""
    fixes = 0

    def walk(graph: onnx.GraphProto) -> None:
        nonlocal fixes
        for init in graph.initializer:
            if init.name == "tmp_14" and init.data_type == _FLOAT:
                arr = numpy_helper.to_array(init)
                init.CopyFrom(numpy_helper.from_array(arr.astype(np.int64), name="tmp_14"))
                fixes += 1
        for vi in list(graph.value_info) + list(graph.input) + list(graph.output):
            if vi.type.HasField("sequence_type"):
                elem = vi.type.sequence_type.elem_type
                if elem.HasField("tensor_type") and elem.tensor_type.elem_type == _FLOAT:
                    elem.tensor_type.elem_type = _INT64
                    fixes += 1
            if (
                vi.name in _SHAPE_VALUE_NAMES
                and vi.type.HasField("tensor_type")
                and vi.type.tensor_type.elem_type == _FLOAT
            ):
                vi.type.tensor_type.elem_type = _INT64
                fixes += 1
        for node in graph.node:
            if node.op_type == "SequenceEmpty" and not any(
                a.name == "dtype" for a in node.attribute
            ):
                node.attribute.append(helper.make_attribute("dtype", _INT64))
                fixes += 1
            for attr in node.attribute:
                if attr.HasField("g"):
                    walk(attr.g)

    walk(model.graph)
    return fixes


def patch_file(path: str | Path) -> int:
    path = Path(path)
    model = onnx.load(str(path), load_external_data=False)
    fixes = patch_graph(model)
    if fixes:
        onnx.save(model, str(path))
    return fixes


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for arg in sys.argv[1:]:
        print(f"{arg}: {patch_file(arg)} type fixes")
