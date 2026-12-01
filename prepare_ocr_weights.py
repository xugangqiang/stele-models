#!/usr/bin/env python3
"""Convert a PaddleOCR inference ONNX model into stele's embedded-inference format.

PaddleOCR 3.x ships official ONNX variants of its OCR models (e.g.
``PP-OCRv6_medium_rec_onnx``) under ``~/.paddlex/official_models/``. stele needs
three adaptations before it can load them:

  1. Rename the ONNX graph output to stele's hardcoded name (``sigmoid_0.tmp_0``
     for detection, ``softmax_11.tmp_0`` for recognition). This is done by
     appending an Identity node, keeping the graph valid.
  2. Pre-optimize the ONNX into ``.ort`` (ORT FlatBuffers) so stele can load it
     with ``GraphOptimizationLevel::Disable``.
  3. Extract the recognition dictionary (``character_dict`` from the model's
     ``inference.yml``) into ``ocr.res``. stele prepends ``blank`` and appends a
     space at load time, so vocab = len(character_dict) + 2 must equal the
     model's output dimension.

Requirements:
    pip install paddleocr>=3.7.0 onnxruntime onnxoptimizer pyyaml
    (Only the ONNX model files are needed at conversion time; a PaddlePaddle
     install is not required. The models can be fetched with
     ``paddlex`` / ``PaddleOCR(engine='onnxruntime')`` beforehand.)

Usage:
    python prepare_ocr_weights.py <model_dir> <out_dir> \
        [--kind det|rec] [--output-name NAME]

    <model_dir>  directory containing ``inference.onnx`` and ``inference.yml``
                 (e.g. ~/.paddlex/official_models/PP-OCRv6_medium_rec_onnx).
    <out_dir>    destination for ``det.onnx``/``det.ort`` or ``rec.*`` + ``ocr.res``.
    --kind       det renames output to sigmoid_0.tmp_0; rec renames to
                 softmax_11.tmp_0 and writes ocr.res. Default: rec.
    --output-name  override the target output name (rarely needed).

The script prints the resulting vocab size and model output dimension so a
mismatch can be spotted before publishing the weights.
"""

import argparse
import os
import sys

import onnx
import onnxoptimizer
import onnxruntime as ort
import yaml

DET_OUTPUT = "sigmoid_0.tmp_0"
REC_OUTPUT = "softmax_11.tmp_0"


def extract_dict(model_dir, out_dir):
    """Write character_dict from inference.yml to ocr.res; return its length."""
    yml = os.path.join(model_dir, "inference.yml")
    if not os.path.exists(yml):
        sys.exit(f"inference.yml not found in {model_dir}")
    with open(yml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    pp = cfg.get("PostProcess", {})
    if pp.get("name") != "CTCLabelDecode" or "character_dict" not in pp:
        sys.exit(f"unexpected PostProcess in {yml}: {pp.get('name')}")
    chars = pp["character_dict"]
    dst = os.path.join(out_dir, "ocr.res")
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        for c in chars:
            f.write(c + "\n")
    print(f"ocr.res: {len(chars)} chars -> stele vocab {len(chars) + 2}", flush=True)
    return len(chars)


def convert(model_dir, out_dir, kind, output_name=None):
    """Rename ONNX output + generate .ort; return output dims for sanity check."""
    target = output_name or (DET_OUTPUT if kind == "det" else REC_OUTPUT)
    src = os.path.join(model_dir, "inference.onnx")
    if not os.path.exists(src):
        sys.exit(f"inference.onnx not found in {model_dir}")

    m = onnx.load(src)
    old = m.graph.output[0].name
    if old != target:
        ident = onnx.helper.make_node(
            "Identity", inputs=[old], outputs=[target], name="stele_rename_out"
        )
        m.graph.node.append(ident)
        m.graph.output[0].name = target

    # Normalize old Paddle-exported ONNX (IR v3 / opset 7) that stores weights as
    # Constant nodes. ORT's optimizer lifts some of these to graph inputs when
    # serializing optimized_model_filepath, producing a .ort with ~53 inputs that
    # stele (which feeds only 'x') cannot load. Convert them to proper initializers
    # first; this is a no-op for newer models (IR v6) that already use initializers.
    n_const = sum(1 for n in m.graph.node if n.op_type == "Constant")
    if n_const:
        m = onnxoptimizer.optimize(
            m, ["extract_constant_to_initializer", "eliminate_deadend", "eliminate_unused_initializer"]
        )
        print(f"  normalized {n_const} Constant nodes -> initializers", flush=True)

    dst_onnx = os.path.join(out_dir, kind + ".onnx")
    dst_ort = os.path.join(out_dir, kind + ".ort")
    onnx.save(m, dst_onnx)
    print(f"{kind}: renamed {old} -> {target}, onnx bytes={os.path.getsize(dst_onnx)}", flush=True)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.optimized_model_filepath = dst_ort
    sess = ort.InferenceSession(dst_onnx, opts, providers=["CPUExecutionProvider"])
    print(f"  .ort outputs: {[o.name for o in sess.get_outputs()]}", flush=True)
    # stele feeds only 'x'; fail loudly if the .ort still has extra inputs.
    inputs = [i.name for i in sess.get_inputs()]
    if inputs != ["x"]:
        sys.exit(f"ERROR: {dst_ort} has inputs {inputs}, expected only ['x'] — stele cannot load it")
    return sess


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--kind", choices=["det", "rec"], default="rec")
    ap.add_argument("--output-name", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.kind == "rec":
        vocab = extract_dict(args.model_dir, args.out_dir)
    convert(args.model_dir, args.out_dir, args.kind, args.output_name)
    # Re-load the saved ONNX (not the ORT session) to inspect output dims:
    # onnxruntime's get_outputs() returns names only in some versions.
    m = onnx.load(os.path.join(args.out_dir, args.kind + ".onnx"))
    out = m.graph.output[0]
    dims = [
        d.dim_value if d.HasField("dim_value") else d.dim_param
        for d in out.type.tensor_type.shape.dim
    ]
    print(f"output dims: {dims}", flush=True)
    if args.kind == "rec" and dims and isinstance(dims[-1], int):
        if dims[-1] != vocab + 2:
            print(
                f"WARNING: model output dim {dims[-1]} != vocab {vocab + 2} "
                "-- stele CTC decode will misread this model",
                file=sys.stderr,
                flush=True,
            )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
