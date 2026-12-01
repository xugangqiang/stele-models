# stele-models

DeepDoc ONNX model weights (`.ort` / `.onnx`) for stele inference.

Weights are distributed as GitHub Release assets (tag `v1.29.0`), mirrored from
HuggingFace `InfiniFlow/deepdoc`. See the stele repo `scripts/prepare-models.sh`
for the download logic.

The `.ort` checksums match ragflow `internal/deepdoc/native/native_integration_test.go`.

## Weight preparation script

`prepare_ocr_weights.py` converts a PaddleOCR 3.x official ONNX model into
stele's embedded format: it renames the graph output to stele's hardcoded name
(det `sigmoid_0.tmp_0`, rec `softmax_11.tmp_0`), pre-optimizes into `.ort`, and
extracts `ocr.res` from the model's `inference.yml`. It also normalizes old
Paddle-exported ONNX (IR v3 / opset 7) by folding `Constant` nodes into
initializers — without this, those models produce a `.ort` with ~53 inputs that
stele cannot load. Finally it checks the `.ort` has a single `x` input and that
the rec output dimension equals `len(character_dict) + 2` (stele's vocab). See
the script's `--help` for usage. Requires `onnx`, `onnxruntime`, `onnxoptimizer`,
`pyyaml`.
