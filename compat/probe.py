import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
STAGES = ("fetch", "parse", "generate", "import", "run", "ort")


def command(args, cwd, data=None):
    return subprocess.run(args, cwd=cwd, capture_output=True, check=True, input=data,
                          text=True, env=dict(os.environ, CGO_ENABLED="0", GOWORK="off")).stdout


def build(root):
    cli = root / "onnx2go"
    command(["go", "build", "-buildvcs=false", "-o", cli, "./cmd/onnx2go"], HERE.parent)
    return cli


def inputs(names, rank):
    if rank == 4 and names in (["input"], ["images"]):
        pixels = np.linspace(0, 1, 784, dtype=np.float32)
        return {names[0]: pixels.reshape(1, 1, 28, 28)}
    if names == ["input"]:
        return {"input": np.array([[5.1, -0.2, 1.4, 0.2]], dtype=np.float32)}
    values = {"input_ids": [2, 8, 9, 10, 11, 3, 0],
              "attention_mask": [1, 1, 1, 1, 1, 1, 0],
              "token_type_ids": [0] * 7}
    return {name: np.array([values[name]], dtype=np.int64) for name in names}


def tensor(array):
    data = array.flatten().tolist()
    if array.dtype == np.float32 and array.ndim == 2:
        return dict(Rows=array.shape[0], Cols=array.shape[1], Data=data)
    return dict(Shape=array.shape, Data=data)


def compare(value, expected):
    shape = value["Shape"] if "Shape" in value else [value["Rows"], value["Cols"]]
    np.testing.assert_equal(tuple(shape), expected.shape)
    actual = np.array(value["Data"], dtype=np.float32).reshape(shape)
    np.testing.assert_equal(np.isfinite(actual).all() and np.isfinite(expected).all(), True)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    return float(np.max(np.abs(actual - expected)))


def reference(path, feed, output):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    errors = {}
    for info, expected, value in zip(session.get_outputs(), session.run(None, feed), output, strict=True):
        errors[info.name] = compare(value, expected)
    return errors


def probe(cli, path, pin):
    result = dict.fromkeys(STAGES, "not run")
    stage = "fetch"
    try:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != pin["sha256"]:
                raise ValueError("SHA-256 mismatch")
        result[stage] = "pass"
        stage = "parse"
        model = onnx.load(path, load_external_data=False)
        if not model.HasField("graph") or {s.domain: s.version for s in model.opset_import} != pin["opsets"]:
            raise ValueError("missing graph or unexpected opset")
        names = [v.name for v in model.graph.input]
        rank = len(model.graph.input[0].type.tensor_type.shape.dim) if names else 0
        del model
        result[stage] = "pass"
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            stage = "generate"
            (work / "go.mod").write_text("module example.org/probe\n\ngo 1.27.0\n")
            command([cli, "generate", path.resolve(), "--output", "model"], work)
            result[stage] = "pass"
            stage = "import"
            (work / "main.go").write_bytes((HERE / "main.go.txt").read_bytes())
            command(["go", "build", "-buildvcs=false", "-o", "infer", "."], work)
            result[stage] = "pass"
            stage = "run"
            feed = inputs(names, rank)
            data = json.dumps([tensor(feed[name]) for name in names])
            weights, = (work / "model").rglob("*.bin")
            output = json.loads(command(["./infer", weights], work, data))
            result[stage] = "pass"
            stage = "ort"
            result["max_abs"] = reference(path, feed, output)
            result[stage] = "pass"
    except Exception as exc:
        result[stage] = "fail"
        result["reason"] = (getattr(exc, "stderr", None) or str(exc)).strip()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    failed = False
    with tempfile.TemporaryDirectory() as directory:
        cli = build(Path(directory))
        for pin in json.loads((HERE / "models.json").read_text()):
            repo = pin["repo"]
            path = args.directory / (repo.replace("/", "_") + ".onnx")
            result = probe(cli, path, pin)
            print(json.dumps({"repo": repo, **result}), flush=True)
            failed |= result["ort"] != "pass"
    raise SystemExit(failed)
