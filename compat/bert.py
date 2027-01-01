import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx

from probe import HERE, build, command, reference, tensor


def rejected(args, work, reason, data=None):
    try:
        command(args, work, data)
    except subprocess.CalledProcessError as exc:
        if reason in exc.stderr:
            return
        raise
    raise AssertionError(f"unexpected success: {args}")


def verify_example(cli, path, work):
    example = work / "example"
    example.mkdir()
    command(["go", "mod", "init", "example.org/app"], example)
    command([cli, "generate", path, "--bert", "--output", "./encoder"], example)
    source = (HERE / "bert.md").read_text().split("```go\n")[1].split("```")[0]
    (example / "main.go").write_text(source)
    np.testing.assert_equal(command(["go", "run", "."], example).strip(), "[1 4 384]")


def verify(cli, path, work):
    module = work / "go.mod"
    original = "module example.org/probe\n\ngo 1.27.0\n"
    module.write_text(original)
    command([cli, "generate", path, "--bert", "--output", "model"], work)
    if module.read_text() != original or (work / "go.sum").exists():
        raise AssertionError("unexpected module changes")
    (work / "main.go").write_bytes((HERE / "main.go.txt").read_bytes())
    command(["go", "build", "-buildvcs=false", "-o", "infer", "."], work)
    weights, = (work / "model").rglob("*.bin")
    runner = ["./infer", weights]
    for batch, length in [(1, 1), (2, 7), (1, 65), (1, 512)]:
        ids = np.arange(batch * length, dtype=np.int64).reshape(batch, length)
        mask = np.ones_like(ids)
        if batch > 1:
            mask[1, -2:] = 0
            ids[1, -2:] = 0
        feed = dict(input_ids=ids, attention_mask=mask, token_type_ids=ids % 2)
        data = json.dumps([tensor(x) for x in feed.values()])
        output = json.loads(command(runner, work, data))
        print(path.name, ids.shape, reference(path, feed, output), flush=True)

    model = onnx.load(path, load_external_data=False)
    altered = work / "changed.onnx"
    for op in ("Erf", "Softmax", "Sub", "Transpose"):
        node = next(n for n in model.graph.node if n.op_type == op)
        original = node.SerializeToString()
        if op == "Erf":
            node.op_type = "Tanh"
        elif op == "Softmax":
            node.attribute[0].i = 1
        elif op == "Transpose":
            node.attribute[0].ints[:] = [0, 1, 2, 3]
        else:
            node.input[0], node.input[1] = node.input[1], node.input[0]
        onnx.save(model, altered)
        rejected([cli, "generate", altered, "--bert", "--output", "bad"], work, "expected")
        node.ParseFromString(original)

    word, = (n.input[0] for n in model.graph.node
             if n.op_type == "Gather" and n.input[1] == "input_ids")
    vocab, = (w.dims[0] for w in model.graph.initializer if w.name == word)
    for index, value in [(0, -1), (0, vocab), (1, 2), (2, 2)]:
        bad = json.loads(data)
        bad[index]["Data"][-1] = value
        reason = "invalid token_type_ids" if index == 2 else "invalid token or mask"
        rejected(runner, work, reason, json.dumps(bad))
    with weights.open("r+b") as stream:
        first = stream.read(1)
        stream.seek(0)
        stream.write(bytes([first[0] ^ 1]))
    rejected(runner, work, "weight checksum", data)
    verify_example(cli, path, work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        cli = build(Path(directory))
        for path in args.models:
            with tempfile.TemporaryDirectory() as work:
                try:
                    verify(cli, path.resolve(), Path(work))
                except subprocess.CalledProcessError as exc:
                    raise SystemExit(exc.stderr.strip() or str(exc)) from exc
