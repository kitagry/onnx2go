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

import bge
import modern
import static_embedding

HERE = Path(__file__).resolve().parent
STAGES = ("fetch", "parse", "generate", "import", "run", "ort")


def command(args, cwd, data=None, **env):
    return subprocess.run(args, cwd=cwd, capture_output=True, check=True, input=data,
                          text=True, env=dict(os.environ, CGO_ENABLED="0", GOWORK="off", **env)).stdout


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
        tokenizer = path.with_suffix(".tokenizer.json")
        if "tokenizer_sha256" in pin:
            if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != pin["tokenizer_sha256"]:
                raise ValueError("tokenizer SHA-256 mismatch")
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
            module = "module example.org/probe\n\ngo 1.27.0\n"
            (work / "go.mod").write_text(module)
            command([cli, "generate", path.resolve(), "--output", "model"], work)
            tokenized = "tokenizer_sha256" in pin
            is_modern = pin.get("repo") == modern.REPO
            is_static = pin.get("repo") == static_embedding.REPO
            if tokenized and not is_static and (work / "model" / "LICENSE-onnxruntime").read_bytes() != (
                    HERE.parent / "internal" / "compiler" / "_runtime" / "LICENSE-onnxruntime").read_bytes():
                raise ValueError("missing ONNX Runtime license")
            if (work / "go.mod").read_text() != module or (work / "go.sum").exists():
                raise ValueError("unexpected module changes")
            result[stage] = "pass"
            stage = "import"
            source = "main.go.txt"
            if tokenized:
                deps = ["github.com/gomlx/go-huggingface/tokenizers/hftokenizer@v0.4.58"]
                if is_static:
                    source, requests = "static.go.txt", static_embedding.BATCHES
                elif is_modern:
                    source, requests = "modern.go.txt", modern.BATCHES
                else:
                    source, requests = "bge.go.txt", bge.REQUESTS
                    deps.append("golang.org/x/text/unicode/norm@v0.38.0")
                command(["go", "get", *deps], work)
            (work / "main.go").write_bytes((HERE / source).read_bytes())
            command(["go", "build", "-mod=readonly", "-buildvcs=false", "-o", "infer", "."], work)
            result[stage] = "pass"
            stage = "run"
            if is_modern or is_static:
                tests = HERE.parent / "internal/compiler" / ("_static_testdata" if is_static else "testdata/modern")
                key = "STATIC_TOKENIZER" if is_static else "MODERNBERT_TOKENIZER"
                for test in tests.glob("*_test.go"):
                    (work / "model" / test.name).write_bytes(test.read_bytes())
                command(["go", "test", "-mod=readonly", "./model"], work,
                        **{key: str(tokenizer.resolve())})
            weights, = (work / "model").rglob("*.bin")
            if tokenized:
                output = command(["./infer", weights, tokenizer.resolve()], work, json.dumps(requests))
            else:
                feed = inputs(names, rank)
                data = json.dumps([tensor(feed[name]) for name in names])
                output = json.loads(command(["./infer", weights], work, data))
            result[stage] = "pass"
            stage = "ort"
            if is_static:
                result["max_abs"] = {"sentence_embedding": static_embedding.verify(output, path, tokenizer, compare)}
            elif is_modern:
                result["max_abs"] = {"logits": modern.verify(output, path, tokenizer, compare, work)}
            elif tokenized:
                result["max_abs"] = {"last_hidden_state": bge.verify(output, path, tokenizer, compare)}
            else:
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
