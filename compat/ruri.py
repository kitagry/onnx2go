import argparse
import hashlib
from pathlib import Path
import struct
import subprocess
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


TEXTS = [
    "検索クエリ: 日本で一番高い山は？",
    "検索文書: 富士山は標高3776メートルで日本一高い山です。",
    "検索文書: 桜の開花時期は地域によって異なります。",
    "検索文書: 北岳は日本で二番目に高い山です。",
]
HASHES = {
    "model.onnx": "18e2360d2e74c9264b410b67e8ba3e3246d428e9746b95a0a49767ef482ba874",
    "tokenizer.json": "0a94ac9a0a02c067bdef25b72ae9f4ee33f48f552e55988d444f6d25eeb1d062",
    "tokenizer.model": "008293028e1a9d9a1038d9b63d989a2319797dfeaa03f171093a57b33a3a8277",
}


def verify_files(folder):
    for name, expected in HASHES.items():
        with (folder / name).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"unexpected checksum for {name}")


def encode(tokenizer):
    rows = tokenizer.encode_batch(TEXTS)
    return np.array([[getattr(row, key) for row in rows] for key in ("ids", "attention_mask")], dtype="<i8")


def inputs(folder):
    import sentencepiece

    sp = sentencepiece.SentencePieceProcessor(model_file=str(folder / "tokenizer.model"))
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=sp.pad_id(), pad_token="<pad>")
    ids, mask = encode(tokenizer)
    reference = sp.encode(TEXTS, add_bos=True, add_eos=True)
    for row, valid, expected in zip(ids, mask, reference, strict=True):
        np.testing.assert_array_equal(row[:len(expected)], expected)
        np.testing.assert_array_equal(row[len(expected):], sp.pad_id())
        np.testing.assert_array_equal(valid, np.arange(len(row)) < len(expected))
    yield ids[:1, :1], mask[:1, :1]
    partial = mask[:2, :7].copy()
    partial[-1, -1] = 0
    yield ids[:2, :7], partial
    yield ids, mask


def rank(y, mask):
    pooled = np.sum(y.astype(np.float64) * mask[..., None], axis=1) / mask.sum(axis=1)[:, None]
    normalized = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    scores = normalized[1:] @ normalized[0]
    return pooled, scores, np.argsort(-scores, kind="stable")


def compare(actual, ref, mask):
    shape = (*mask.shape, 768)
    for values in (actual, ref):
        np.testing.assert_equal(values.shape, shape)
        np.testing.assert_equal(np.isfinite(values).all(), True)
    np.testing.assert_allclose(actual, ref, atol=1e-5, rtol=1e-4, equal_nan=False)
    error = np.abs(actual - ref)
    for label, select in (("valid", mask > 0), ("pad", mask == 0)):
        if select.any():
            print(shape, label, error[select].size, "max absolute error", error[select].max())


def check_rank(y, ref, mask):
    means, scores, order = rank(y, mask)
    expected = np.array([row[m.astype(bool)].astype(np.float64).mean(axis=0)
                         for row, m in zip(ref, mask, strict=True)])
    query = expected[0]
    cos = np.array([np.dot(query, v) / (np.linalg.norm(query) * np.linalg.norm(v))
                    for v in expected[1:]])
    for actual, target in ((means, expected), (scores, cos)):
        np.testing.assert_equal(np.isfinite(actual).all() and np.isfinite(target).all(), True)
        np.testing.assert_allclose(actual, target, atol=1e-5, rtol=1e-4)
    np.testing.assert_array_equal(order, np.argsort(-cos, kind="stable"))
    for i in order:
        print(f"{scores[i]:.8f}", TEXTS[i + 1])


def session(folder):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])


def run(stream, ids, mask):
    stream.stdin.write(struct.pack("<QQ", *ids.shape) + ids.tobytes() + mask.tobytes())
    stream.stdin.flush()
    batch, length, width, ns = struct.unpack("<4Q", stream.stdout.read(32))
    np.testing.assert_equal((batch, length, width), (*ids.shape, 768))
    data = stream.stdout.read(batch * length * width * 4)
    return np.frombuffer(data, "<f4").reshape(batch, length, width), ns / 1e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    verify_files(args.folder)
    runtime = session(args.folder)
    with subprocess.Popen(["./worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        for ids, mask in inputs(args.folder):
            start = time.perf_counter()
            ref, = runtime.run(None, {"input_ids": ids, "attention_mask": mask})
            elapsed = (time.perf_counter() - start) * 1000
            actual, ms = run(worker, ids, mask)
            print("single sample (ms)", "Go", ms, "ORT", elapsed)
            compare(actual, ref, mask)
            if len(ids) == len(TEXTS):
                check_rank(actual, ref, mask)
        worker.stdin.close()
        if worker.wait():
            raise RuntimeError("worker failed")


if __name__ == "__main__":
    main()
